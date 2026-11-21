#!/usr/bin/env python
# coding: utf-8

import os
import json
import numpy as np
import pandas as pd
import pysam
from tqdm import tqdm
from pathlib import Path
from collections import defaultdict
from itertools import combinations
from ._lib._analysis import DEFAULT_ANALYSIS, analysis_subdir, row_analysis
from ._lib import _evidence_labels as EL
from ._lib import _report_worker as _rpt

# ============================================================
# Helpers — unchanged from previous version (load LLM JSONs)
# ============================================================

def load_LLM_res(sub_root_path, model_type, candidate_type):
    res = []
    label_reason, label_conclusion = model_type + "_Reasoning", model_type + "_Conclusion"
    sub_root_path = Path(sub_root_path)
    loading_list = (
        {p.name.split('.json')[0]: p for p in sub_root_path.iterdir()
         if p.suffix == '.json'}
        if sub_root_path.is_dir() else {}
    )
    for GeneName, loading_path in loading_list.items():
        with loading_path.open("r", encoding='utf-8') as f:
            Evaluation = json.load(f)
        res.append([GeneName, Evaluation['Reasoning'], Evaluation['Conclusion']])
    res = pd.DataFrame(res, columns=[candidate_type, label_reason, label_conclusion])
    return res


def load_DatabaseLLM_res(sub_root_path):
    res = []
    loading_list = {p.name.split('.json')[0]: p for p in Path(sub_root_path).iterdir() if p.suffix == '.json'}
    for GeneName, loading_path in loading_list.items():
        with loading_path.open("r", encoding='utf-8') as f:
            Evaluation = json.load(f)
        res.append([GeneName, Evaluation['reasoning'], Evaluation['conclusion'], Evaluation['zygosity']])
    res = pd.DataFrame(res, columns=['varId', 'Database_Reasoning', 'Database_Conclusion', 'Database_Zygosity'])
    return res

def load_patient_hpo_terms(work_dir):
    """
    Each sample's input HPO terms as "HP:0000123|Term name; ..." strings.

    Read from the JSON PhenotypeAgent already wrote, not from the ontology.
    _parse_patient_hpo_terms resolved every ID to its name when it ran and
    stored both, so the names are available here without loading hp.obo and
    without this function taking a reference path it otherwise has no use for.

    A sample whose only entry is the HP:0000001 placeholder supplied no
    phenotype; it comes back empty rather than carrying a term nobody entered.

    Returns {} when the file is absent, so a run that skipped PhenotypeAgent
    still writes a manifest, with the column left blank.
    """
    term_path = Path(work_dir) / "Agents" / "Phenotype" / "HPO" / "Patients_HPO_Term.json"
    if not term_path.exists():
        print(f"  HPO terms not found at {term_path}; hpo_terms left blank")
        return {}

    with term_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    # The third field is 1 for a term the patient actually has and 0 for the
    # HP:0000001 stand-in, which is the writer's way of saying "none given".
    return {
        str(sample_id): "; ".join(
            f"{hpo_id}|{name}" for hpo_id, name, flag in entries if flag
        )
        for sample_id, entries in raw.items()
    }

def _literature_scope(work_dir):
    """
    Which genes the Literature agent was ever going to look at.

    It searches only genes with no HPO annotation - the candidate novel
    disease genes - so a gene HPO already annotates was never searched, and
    calling that "nothing found" states the opposite of the truth. Among the
    genes it did search, the ones that produced abstracts are the only ones
    where an empty answer means the evaluation failed.

    Returns (annotated, with_abstracts). Either is None when its source is
    missing, which keeps the labelling conservative rather than wrong.
    """
    root = Path(work_dir) / "Agents" / "Phenotype"

    annotated = None
    map_path = root / "HPO" / "HPO_MAP.json"
    if map_path.exists():
        with map_path.open("r", encoding="utf-8") as f:
            annotated = set(json.load(f).keys())

    with_abstracts = None
    abstract_dir = root / "GeneAbstract"
    if abstract_dir.is_dir():
        with_abstracts = {p.stem for p in abstract_dir.glob("*.json")}

    return annotated, with_abstracts

def _has_rna_path(row):
    """Whether this samplesheet row supplied an RNA file."""
    value = getattr(row, "rna_path", None)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return bool(str(value).strip())


def _clinvar_varids(row):
    """
    The variants DatabaseAgent actually evaluated, or None.

    DatabaseAgent inner-joins the candidates against the ClinVar table before
    it runs, so a variant absent from ClinVar never reaches it and leaves no
    file. That is an ordinary outcome, not a failure, and this list is what
    separates the two.
    """
    path = getattr(row, "clinvar_filtered_path", None)
    if path is None or (isinstance(path, float) and pd.isna(path)):
        return None
    path = Path(path)
    if not path.exists():
        return None
    try:
        return set(pd.read_feather(path, columns=["varId"])["varId"])
    except Exception:
        return None

def _merge_trio_annotation(data, trio_annotation_path):
    """
    Attach what the proband's relatives carried.

    Merged on varId alone: who transmitted a variant is a property of the
    variant in this family, not of the gene row it happens to sit on, so one
    record broadcasts to every gene it was annotated against.

    The columns exist whether or not relatives were supplied, so no report
    has to be read with the question "is this blank because nobody looked, or
    because there was nothing to find".
    """
    cols = ["trio_origin", "trio_note", "sibling_sharing",
            "mother_GT", "mother_state", "mother_DP", "mother_AD",
            "mother_affected",
            "father_GT", "father_state", "father_DP", "father_AD",
            "father_affected"]

    ann = None
    if trio_annotation_path and Path(trio_annotation_path).exists():
        ann = pd.read_feather(trio_annotation_path)

    if ann is None or ann.empty:
        # Label columns say why they are empty. GT, DP and AD stay blank:
        # they are data fields, and prose in a depth column breaks whoever
        # parses the file rather than informing them. An empty DP already
        # means "no depth here" on the normal path, so filling it with text
        # only when relatives are absent would be the inconsistent choice.
        defaults = {
            "trio_origin": "no_relatives",
            "trio_note": "no_trio_sheet_supplied_for_this_proband",
            "sibling_sharing": "no_relatives_supplied",
            "mother_state": "not_provided", "mother_affected": "not_provided",
            "father_state": "not_provided", "father_affected": "not_provided",
        }
        for c in cols:
            data[c] = defaults.get(c, "")
        return data

    keep = ["varId"] + [c for c in cols if c in ann.columns]
    data = data.merge(ann[keep].drop_duplicates("varId"), on="varId", how="left")
    for c in cols:
        if c not in data.columns:
            data[c] = ""
    # A candidate with no annotation row should not occur - the annotation is
    # built from this same candidate table - so it gets a name of its own
    # rather than being folded into "no relatives were given".
    label_defaults = {
        "trio_origin": "not_annotated",
        "trio_note": "variant_absent_from_trio_annotation",
        "sibling_sharing": "",
        "mother_state": "not_provided", "mother_affected": "not_provided",
        "father_state": "not_provided", "father_affected": "not_provided",
    }
    for c in cols:
        data[c] = data[c].fillna(label_defaults.get(c, ""))
    return data

def _fill_missing_labels(data, sample_has_rna, clinvar_varids,
                         lit_annotated=None, lit_with_abstracts=None):
    """
    Name every blank the agents left, before the blanks become empty strings.

    Runs while a missing answer is still NaN - the only point at which it can
    be told apart from an answer the model actually gave. After the fillna
    below, "the agent had nothing to work from", "the agent chose not to ask"
    and "the call failed" are the same empty cell, and they mean opposite
    things to whoever reads the report.

    Every label written here is inert downstream; see _lib/_evidence_labels.

    Args:
        sample_has_rna: whether this sample supplied an RNA file at all. Taken
            from the samplesheet, not from the data: a sample can supply a BAM
            and still have no FRASER or OUTRIDER results, and that is a third
            state worth keeping apart from both.
        clinvar_varids: the variants DatabaseAgent actually saw, or None when
            that list is unavailable.
    """
    def put(mask, prefix, conclusion, reason, event=None):
        if mask is None or not mask.any():
            return
        if f"{prefix}_Conclusion" in data.columns:
            data.loc[mask, f"{prefix}_Conclusion"] = conclusion
        if f"{prefix}_Reasoning" in data.columns:
            data.loc[mask, f"{prefix}_Reasoning"] = reason
        if event is not None and f"{prefix}_Event" in data.columns:
            data.loc[mask, f"{prefix}_Event"] = event

    # ---- Database -------------------------------------------------------
    if "Database_Conclusion" in data.columns:
        gap = data["Database_Conclusion"].isna()
        if clinvar_varids is None:
            # Without the filtered list the two cases cannot be separated.
            # Absence from ClinVar is overwhelmingly the common one, so
            # calling everything a failure would cry wolf on every report.
            absent, lost = gap, None
        else:
            absent = gap & ~data["varId"].isin(clinvar_varids)
            lost = gap & ~absent
        put(absent, "Database", EL.NO_CLINVAR, EL.clinvar_reason())
        put(lost, "Database", EL.FAILED, EL.database_failed_reason())
        if "Database_Zygosity" in data.columns:
            data.loc[gap, "Database_Zygosity"] = "no information"

    # ---- InSilico -------------------------------------------------------
    if "Insilico_Conclusion" in data.columns:
        gap = data["Insilico_Conclusion"].isna()
        if "rank_InSilico" in data.columns:
            rank = pd.to_numeric(data["rank_InSilico"], errors="coerce")
        else:
            rank = pd.Series(np.nan, index=data.index)
        # An unranked variant was not reviewed either, and saying so is
        # closer to the truth than reporting it as a failure.
        truncated = gap & ((rank > EL.INSILICO_RANK_MAX) | rank.isna())
        if truncated.any():
            data.loc[truncated, "Insilico_Conclusion"] = EL.NOT_EVALUATED
            data.loc[truncated, "Insilico_Reasoning"] = \
                rank[truncated].map(EL.insilico_reason)
        put(gap & ~truncated, "Insilico", EL.FAILED, EL.failed_reason("InSilico"))

    # ---- Phenotype agents -----------------------------------------------
    # HPO runs on every gene with no threshold and no data prerequisite, so a
    # blank there can only be a failure. OMIM and Literature both have a
    # legitimate empty case, which from here is indistinguishable from one.
    put(data["HPO_Conclusion"].isna() if "HPO_Conclusion" in data.columns else None,
        "HPO", EL.FAILED, EL.failed_reason("HPO"))
    put(data["OMIM_Conclusion"].isna() if "OMIM_Conclusion" in data.columns else None,
        "OMIM", EL.NO_INFORMATION,
        EL.no_information_reason("OMIM", "OMIM clinical-features entry"))
    if "Literature_Conclusion" in data.columns:
        gap = data["Literature_Conclusion"].isna()
        genes = data["geneSymbol"]

        # Already annotated in HPO, so outside the agent's remit entirely.
        skipped = (gap & genes.isin(lit_annotated)) if lit_annotated is not None \
                  else pd.Series(False, index=data.index)
        put(skipped, "Literature", EL.NOT_SEARCHED, EL.not_searched_reason())

        rest = gap & ~skipped
        if lit_with_abstracts is None:
            put(rest, "Literature", EL.NO_INFORMATION,
                EL.no_information_reason("Literature", "rare-disease literature"))
        else:
            # Abstracts on disk mean the search succeeded, so a missing answer
            # is the model's, not PubMed's.
            fetched = rest & genes.isin(lit_with_abstracts)
            put(rest & ~fetched, "Literature", EL.NO_INFORMATION,
                EL.no_information_reason("Literature", "rare-disease literature"))
            put(fetched, "Literature", EL.FAILED, EL.failed_reason("Literature"))

    # ---- RNA, four states per level -------------------------------------
    flags = EL.rna_flags(data)
    levels = (
        ("gene", "RNA_GeneLevel", EL.RNA_GENE_COLS,
         flags["Is_outlier"] | flags["Is_Splicing_gene"],
         EL.rna_gene_reason, ["Outrider_zScore", "Fraser_GenePvalue"]),
        ("variant", "RNA_VarLevel", EL.RNA_VARIANT_COLS,
         flags["Is_Splicing_variant"] | flags["Is_ASE"],
         EL.rna_variant_reason,
         ["Fraser_pvaluesBetaBinomial_jaccard", "ASE_PVAL"]),
    )
    for level, prefix, needed, significant, reason_fn, value_cols in levels:
        if f"{prefix}_Conclusion" not in data.columns:
            continue
        gap = data[f"{prefix}_Conclusion"].isna()
        if not gap.any():
            continue

        if not sample_has_rna:
            put(gap, prefix, EL.NOT_PROVIDED, EL.rna_absent_reason(level),
                event=EL.NOT_PROVIDED)
            continue

        # Judged per level, not per sample: ASE runs on one sample while
        # FRASER and OUTRIDER need a cohort, so a case with a BAM but no
        # usable background has allelic data and nothing else.
        measured = data[[c for c in needed if c in data.columns]].notna().any().any()
        if not measured:
            put(gap, prefix, EL.NO_RESULTS, EL.rna_no_results_reason(level),
                event=EL.NO_RESULTS)
            continue

        below = gap & ~significant
        if below.any():
            data.loc[below, f"{prefix}_Conclusion"] = EL.NOT_EVALUATED
            if f"{prefix}_Event" in data.columns:
                data.loc[below, f"{prefix}_Event"] = EL.NOT_EVALUATED
            a, b = (data.loc[below, c] if c in data.columns
                    else pd.Series(np.nan, index=data.index[below])
                    for c in value_cols)
            data.loc[below, f"{prefix}_Reasoning"] = [
                reason_fn(x, y) for x, y in zip(a, b)]

        # Passed the threshold and still has no answer: the model call failed,
        # or the agent dropped it. Kept separate from "below threshold" on
        # purpose - reporting it as clean would hide the gap.
        put(gap & significant, prefix, EL.FAILED,
            EL.failed_reason(f"RNA {level}-level"), event=EL.FAILED)

    return data

def load_RNALLM_res(sub_root_path, model_type, candidate_type):
    res = []
    label_reason, label_event, label_conclusion = (
        model_type + "_Reasoning", model_type + "_Event", model_type + "_Conclusion"
    )
    loading_list = {p.name.split('.json')[0]: p for p in Path(sub_root_path).iterdir() if p.suffix == '.json'}
    for GeneName, loading_path in loading_list.items():
        with loading_path.open("r", encoding='utf-8') as f:
            Evaluation = json.load(f)
        res.append([GeneName, Evaluation['Reasoning'], Evaluation['Event'], Evaluation['Conclusion']])
    res = pd.DataFrame(res, columns=[candidate_type, label_reason, label_event, label_conclusion])
    return res


# ============================================================
# Tandem Repeat Detection — unchanged
# ============================================================

def best_tandem_repeat(seq: str, min_k: int = 1, max_k: int = 6, min_repeats: int = 3):
    n = len(seq)
    best_k, best_motif, best_rep = 0, "", 0

    for k in range(min_k, min(max_k, n // min_repeats) + 1):
        for i in range(n - k * min_repeats + 1):
            motif = seq[i:i + k]
            if "N" in motif:
                continue

            rep = 1
            j = i + k
            while j + k <= n and seq[j:j + k] == motif:
                rep += 1
                j += k

            if rep >= min_repeats and rep > best_rep:
                best_k, best_motif, best_rep = k, motif, rep

    return best_k, best_motif, best_rep


def TandemRepeatDetection(data, fa):
    MOTIF_MIN_REPEATS = 10
    W_REPEAT = 30
    MIN_K = 1
    MAX_K = 6
    output_df = data[['varId', 'Chromosome', 'Pos', 'HGVSc']]
    sub_res = []
    for row in output_df.itertuples(index=True):
        if "del" not in row.HGVSc and "dup" not in row.HGVSc:
            sub_res.append([0, False, "", 0, 0, ""])
            continue
        chrom = row.Chromosome
        pos = row.Pos
        _, _, ref, alt = row.varId.split('_')
        length = abs(len(ref) - len(alt))
        start = max(0, (pos - 1) - W_REPEAT)
        end = (pos - 1) + W_REPEAT + 1
        try:
            seq = fa.fetch(chrom, start, end).upper()
        except KeyError:
            seq = ""
            sub_res.append([length, False, "", 0, 0, seq])
            continue

        k, motif, rep = best_tandem_repeat(seq, min_k=MIN_K, max_k=MAX_K, min_repeats=3)
        sub_res.append([length, rep >= MOTIF_MIN_REPEATS, motif if rep > 0 else "",
                        k if rep > 0 else 0, rep, seq])
    sub_res = pd.DataFrame(
        sub_res,
        columns=['length', 'has_repeat_motif', 'best_repeat_motif',
                 'best_repeat_k', 'best_repeat_repeats', 'seq_pos_pm30'],
    )
    output_df = pd.concat([output_df, sub_res], axis=1)
    output_df = output_df.drop(columns=['Chromosome', 'Pos'])
    return output_df


# ============================================================
# Pairwise (Copeland) — unchanged from new version
# ============================================================

PK_PHENO_SCORE = {
    "not fit": 0, "partial fit": 1, "good fit": 2, "strong": 3,
}
PK_CLINVAR_SCORE = {
    "against": 0, "neutral": 1, "supporting": 2, "convincing": 3,
}
PK_RNA_SCORE = {
    "strong rna evidence": 2.0, "weak rna evidence": 1.0,
}
PK_INSILICO_SCORE = {
    "weak": 1.0, "moderate": 2.0, "strong": 3.0,
}


def _pk_norm(x):
    if x is None or pd.isna(x):
        return ""
    s = str(x).strip().lower().replace("_", " ").replace("-", " ")
    s = " ".join(s.split())
    if s in {"not fit", "no fit"}:
        return "not fit"
    if s in {"partial fit", "partially fit", "partial"}:
        return "partial fit"
    if s in {"good fit", "good"}:
        return "good fit"
    if s in {"stand alone strong evidence", "standalone strong evidence", "strong evidence", "strong"}:
        return "strong"
    if s in {"against", "neutral", "supporting", "convincing"}:
        return s
    if s in {"strong rna evidence", "weak rna evidence", "no rna evidence", "no evidence"}:
        return s
    if s in {"weak", "moderate", "strong"}:
        return s
    return s


def _pk_to_bool(x):
    if isinstance(x, bool):
        return x
    if x is None or pd.isna(x):
        return False
    return str(x).strip().lower() in {"true", "t", "1", "yes", "y"}


def _pk_to_float(x, default=np.nan):
    val = pd.to_numeric(x, errors="coerce")
    if pd.isna(val):
        return default
    return float(val)


def _pk_clean_str(x):
    if x is None or pd.isna(x):
        return ""
    s = str(x).strip()
    if s.lower() == "nan":
        return ""
    return s


def _pk_best_rna_label(row):
    gene_label = _pk_norm(row.get("RNA_GeneLevel_Conclusion", ""))
    var_label = _pk_norm(row.get("RNA_VarLevel_Conclusion", ""))
    gene_score = PK_RNA_SCORE.get(gene_label, 0.0)
    var_score = PK_RNA_SCORE.get(var_label, 0.0)
    if var_score > gene_score:
        return var_label
    if gene_score > 0:
        return gene_label
    if var_score > 0:
        return var_label
    return ""


def _pk_metric_from_row(row):
    rank = _pk_to_float(row.get("Diagnostic_Engine_Rank", np.nan), default=np.inf)
    if not np.isfinite(rank):
        rank = np.inf

    pheno_label = _pk_norm(row.get("HPO_Conclusion", ""))
    pheno_score = float(PK_PHENO_SCORE.get(pheno_label, 0))

    clinvar_label = _pk_norm(row.get("Database_Conclusion", ""))
    clinvar_score = float(PK_CLINVAR_SCORE.get(clinvar_label, 0))

    rna_label = _pk_best_rna_label(row)
    rna_score = float(PK_RNA_SCORE.get(rna_label, 0.0))

    frameshift = int(_pk_to_bool(row.get("frame_shift", False)))

    inheritance_match = _pk_to_float(row.get("inheritance_match", 1), default=1.0)
    if pd.isna(inheritance_match):
        inheritance_match = 1.0

    insilico_label = _pk_norm(row.get("Insilico_Conclusion", ""))
    insilico_rank = _pk_to_float(row.get("rank_InSilico", np.nan), default=np.inf)   # ← FIXED column name
    if not np.isfinite(insilico_rank):
        insilico_rank = np.inf

    if insilico_rank <= 100:
        insilico_score = float(PK_INSILICO_SCORE.get(insilico_label, 0.0))
    else:
        insilico_score = 0.0

    return {
        "diag_rank": float(rank),
        "pheno_label": pheno_label,
        "pheno_score": pheno_score,
        "clinvar_label": clinvar_label,
        "clinvar_score": clinvar_score,
        "rna_label": rna_label,
        "rna_score": rna_score,
        "frameshift": frameshift,
        "inheritance_match": float(inheritance_match),
        "insilico_label": insilico_label,
        "insilico_rank": float(insilico_rank),
        "insilico_score": insilico_score,
    }


def _pk_compound_mean_metrics(member_metrics):
    if len(member_metrics) == 1:
        return member_metrics[0]
    diag_vals = [m["diag_rank"] for m in member_metrics if np.isfinite(m["diag_rank"])]
    diag_rank_mean = float(np.mean(diag_vals)) if diag_vals else np.inf
    return {
        "diag_rank": diag_rank_mean,
        "pheno_label": "mean(" + ",".join(sorted(set(str(m["pheno_label"]) for m in member_metrics))) + ")",
        "pheno_score": float(np.mean([m["pheno_score"] for m in member_metrics])),
        "clinvar_label": "mean(" + ",".join(sorted(set(str(m["clinvar_label"]) for m in member_metrics))) + ")",
        "clinvar_score": float(np.mean([m["clinvar_score"] for m in member_metrics])),
        "rna_label": "mean(" + ",".join(sorted(set(str(m["rna_label"]) for m in member_metrics))) + ")",
        "rna_score": float(np.mean([m["rna_score"] for m in member_metrics])),
        "frameshift": float(np.mean([m["frameshift"] for m in member_metrics])),
        "inheritance_match": float(np.mean([m["inheritance_match"] for m in member_metrics])),
        "insilico_label": "mean(" + ",".join(sorted(set(str(m["insilico_label"]) for m in member_metrics))) + ")",
        "insilico_rank": float(np.min([m["insilico_rank"] for m in member_metrics if pd.notna(m["insilico_rank"])])) if any(pd.notna(m["insilico_rank"]) for m in member_metrics) else np.inf,
        "insilico_score": float(np.mean([m["insilico_score"] for m in member_metrics])),
    }


def _pk_pick_stronger_member(member_ids, variant_metrics):
    best_vid = None
    best_key = None
    for vid in member_ids:
        m = variant_metrics[vid]
        key = (
            float(m["diag_rank"]),
            -float(m["pheno_score"]),
            -float(m["clinvar_score"]),
            -float(m["rna_score"]),
            -float(m["inheritance_match"]),
            -float(m["frameshift"]),
            str(vid),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_vid = vid
    return best_vid, variant_metrics[best_vid]


def _pk_criterion_vote(a_val, b_val, lower_is_better=False):
    if pd.isna(a_val) and pd.isna(b_val):
        return "tie"
    if pd.isna(a_val):
        return "B"
    if pd.isna(b_val):
        return "A"
    if lower_is_better:
        if a_val < b_val:
            return "A"
        if b_val < a_val:
            return "B"
        return "tie"
    if a_val > b_val:
        return "A"
    if b_val > a_val:
        return "B"
    return "tie"


def _pk_compare(metrics_a, metrics_b):
    rank_vote = _pk_criterion_vote(float(metrics_a["diag_rank"]), float(metrics_b["diag_rank"]), lower_is_better=True)
    pheno_vote = _pk_criterion_vote(float(metrics_a.get("pheno_score", 0.0)), float(metrics_b.get("pheno_score", 0.0)))
    clinvar_vote = _pk_criterion_vote(float(metrics_a.get("clinvar_score", 0.0)), float(metrics_b.get("clinvar_score", 0.0)))
    rna_vote = _pk_criterion_vote(float(metrics_a.get("rna_score", 0.0)), float(metrics_b.get("rna_score", 0.0)))
    inheritance_vote = _pk_criterion_vote(float(metrics_a.get("inheritance_match", 1.0)), float(metrics_b.get("inheritance_match", 1.0)))
    frameshift_vote = _pk_criterion_vote(float(metrics_a.get("frameshift", 0)), float(metrics_b.get("frameshift", 0)))

    primary_votes = [rank_vote, pheno_vote, clinvar_vote, rna_vote, inheritance_vote, frameshift_vote]
    votes_a = sum(v == "A" for v in primary_votes)
    votes_b = sum(v == "B" for v in primary_votes)
    votes_tie = sum(v == "tie" for v in primary_votes)

    insilico_vote = "not_used"
    tie_reason = ""

    if votes_a > votes_b:
        winner = "A"
    elif votes_b > votes_a:
        winner = "B"
    else:
        insilico_vote = _pk_criterion_vote(
            float(metrics_a.get("insilico_score", 0.0)),
            float(metrics_b.get("insilico_score", 0.0)),
        )
        if insilico_vote == "A":
            winner = "A"
            tie_reason = "tie_break_by_insilico"
        elif insilico_vote == "B":
            winner = "B"
            tie_reason = "tie_break_by_insilico"
        else:
            rank_a = float(metrics_a["diag_rank"])
            rank_b = float(metrics_b["diag_rank"])
            if rank_a < rank_b:
                winner = "A"
                tie_reason = "tie_break_by_rank"
            elif rank_b < rank_a:
                winner = "B"
                tie_reason = "tie_break_by_rank"
            else:
                winner = "tie"
                tie_reason = "full_tie"

    return {
        "votes_A": votes_a, "votes_B": votes_b, "votes_tie": votes_tie,
        "winner": winner, "tie_breaker": tie_reason,
        "rank_point": rank_vote, "pheno_level_point": pheno_vote,
        "clinvar_point": clinvar_vote, "rna_point": rna_vote,
        "inheritance_point": inheritance_vote, "frameshift_point": frameshift_vote,
        "insilico_point": insilico_vote,
    }


def _pk_build_compound_group_ids(vdf, sampleid=""):
    vdf = vdf.copy()
    vdf["compound_het_group_id"] = ""
    if "partner" not in vdf.columns or vdf.empty:
        return vdf

    valid_keys = set(zip(vdf["geneSymbol"].astype(str), vdf["varId"].astype(str)))

    for idx, row in vdf.iterrows():
        gene = str(row.get("geneSymbol", ""))
        vid = str(row.get("varId", ""))
        partner = _pk_clean_str(row.get("partner", ""))
        if partner == "":
            continue
        if (gene, partner) not in valid_keys:
            continue
        pair = sorted([vid, partner])
        gid = f"{sampleid}|{gene.upper()}|CH|{pair[0]}|{pair[1]}"
        vdf.at[idx, "compound_het_group_id"] = gid

    return vdf


def PairWiseComp(data, tier=(1, 2), sampleid=""):
    """
    Code2-consistent entity-level Copeland pairwise majority voting.

    Returns (res_df, pk_log_df). The log is intentionally discarded by callers.
    """
    if data is None or data.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = data.copy()
    if "Tier" not in df.columns:
        df["Tier"] = np.nan
    df["TierNum"] = pd.to_numeric(df["Tier"], errors="coerce")
    tier_set = {int(x) for x in tier}
    vdf = df[df["TierNum"].isin([float(x) for x in tier_set])].copy()
    if vdf.empty:
        return pd.DataFrame(), pd.DataFrame()

    defaults = {
        "varId": "",
        "geneSymbol": "",
        "Diagnostic_Engine_Rank": np.inf,
        "HPO_Conclusion": "",
        "Database_Conclusion": "",
        "RNA_GeneLevel_Conclusion": "",
        "RNA_VarLevel_Conclusion": "",
        "frame_shift": False,
        "Insilico_Conclusion": "",
        "rank_InSilico": np.inf,                            # ← FIXED column name
        "inheritance_match": 1,
        "partner": "",
        "HGVSc": "",
        "HGVSp": "",
    }
    for col, default in defaults.items():
        if col not in vdf.columns:
            vdf[col] = default

    vdf["varId"] = vdf["varId"].astype(str)
    vdf["geneSymbol"] = vdf["geneSymbol"].astype(str)
    vdf = vdf.drop_duplicates(subset=["geneSymbol", "varId"], keep="first").reset_index(drop=True)
    vdf = _pk_build_compound_group_ids(vdf, sampleid=sampleid)

    variant_metrics = {}
    variant_rows = {}
    variant_member_sort_keys = {}
    for _, row in vdf.iterrows():
        vid = str(row["varId"])
        metric = _pk_metric_from_row(row)
        variant_metrics[vid] = metric
        variant_rows[vid] = row
        variant_member_sort_keys[vid] = (
            float(metric["diag_rank"]),
            -float(metric["pheno_score"]),
            -float(metric["clinvar_score"]),
            -float(metric["rna_score"]),
            -float(metric["inheritance_match"]),
            -float(metric["frameshift"]),
            vid,
        )

    entities = []
    used_variants = set()

    grouped = vdf[vdf["compound_het_group_id"].astype(str).str.strip().ne("")]
    for gid, gmem in grouped.groupby("compound_het_group_id", sort=False):
        mem_ids = gmem["varId"].astype(str).tolist()
        mem_ids = [vid for vid in mem_ids if vid in variant_metrics]
        if len(set(mem_ids)) < 2:
            continue
        mem_ids = list(dict.fromkeys(mem_ids))
        used_variants.update(mem_ids)
        entities.append({
            "entity_id": f"COMPOUND::{gid}",
            "entity_type": "compound",
            "compound_het_group_id": gid,
            "member_variant_ids": mem_ids,
            "members_df": gmem.copy(),
        })

    singles = vdf[~vdf["varId"].astype(str).isin(used_variants)].copy()
    for _, row in singles.iterrows():
        vid = str(row["varId"])
        entities.append({
            "entity_id": f"SINGLE::{sampleid}::{vid}",
            "entity_type": "single",
            "compound_het_group_id": "",
            "member_variant_ids": [vid],
            "members_df": pd.DataFrame([row]),
        })

    if len(entities) == 0:
        return pd.DataFrame(), pd.DataFrame()

    entity_by_id = {e["entity_id"]: e for e in entities}

    entity_metrics = {}
    entity_stronger_metrics = {}
    entity_stronger_member_id = {}
    entity_rank_for_sort = {}
    entity_member_order = {}
    entity_meta = {}

    for entity in entities:
        eid = entity["entity_id"]
        member_ids = [str(x) for x in entity["member_variant_ids"]]
        member_metrics = [variant_metrics[vid] for vid in member_ids]
        if entity["entity_type"] == "single":
            mean_metric = member_metrics[0]
            stronger_vid = member_ids[0]
            stronger_metric = member_metrics[0]
        else:
            mean_metric = _pk_compound_mean_metrics(member_metrics)
            stronger_vid, stronger_metric = _pk_pick_stronger_member(member_ids, variant_metrics)
        entity_metrics[eid] = mean_metric
        entity_stronger_metrics[eid] = stronger_metric
        entity_stronger_member_id[eid] = stronger_vid
        entity_rank_for_sort[eid] = float(mean_metric["diag_rank"])
        entity_member_order[eid] = sorted(member_ids, key=lambda vid: variant_member_sort_keys[vid])

        members_df = entity["members_df"]
        entity_meta[eid] = {
            "entity_id": eid,
            "entity_type": entity["entity_type"],
            "compound_het_group_id": entity["compound_het_group_id"],
            "member_variant_ids": "|".join(member_ids),
            "geneSymbol_set": "|".join(sorted(set(members_df["geneSymbol"].astype(str).tolist()))),
            "HGVSc_set": "|".join(sorted(set(members_df["HGVSc"].astype(str).tolist()))) if "HGVSc" in members_df.columns else "",
            "HGVSp_set": "|".join(sorted(set(members_df["HGVSp"].astype(str).tolist()))) if "HGVSp" in members_df.columns else "",
        }

    ent_ids = [e["entity_id"] for e in entities]
    win = {eid: 0 for eid in ent_ids}
    loss = {eid: 0 for eid in ent_ids}
    tie_count = {eid: 0 for eid in ent_ids}
    pk_logs = []

    for i in range(len(ent_ids)):
        eid_a = ent_ids[i]
        ent_a = entity_by_id[eid_a]
        meta_a = entity_meta[eid_a]
        for j in range(i + 1, len(ent_ids)):
            eid_b = ent_ids[j]
            ent_b = entity_by_id[eid_b]
            meta_b = entity_meta[eid_b]

            if ent_a["entity_type"] == "single":
                met_a = entity_metrics[eid_a]
                used_mode_a = "single"
                used_member_a = entity_stronger_member_id[eid_a]
            else:
                if ent_b["entity_type"] == "single":
                    met_a = entity_stronger_metrics[eid_a]
                    used_mode_a = "compound_stronger_member"
                    used_member_a = entity_stronger_member_id[eid_a]
                else:
                    met_a = entity_metrics[eid_a]
                    used_mode_a = "compound_mean"
                    used_member_a = "|".join(ent_a["member_variant_ids"])

            if ent_b["entity_type"] == "single":
                met_b = entity_metrics[eid_b]
                used_mode_b = "single"
                used_member_b = entity_stronger_member_id[eid_b]
            else:
                if ent_a["entity_type"] == "single":
                    met_b = entity_stronger_metrics[eid_b]
                    used_mode_b = "compound_stronger_member"
                    used_member_b = entity_stronger_member_id[eid_b]
                else:
                    met_b = entity_metrics[eid_b]
                    used_mode_b = "compound_mean"
                    used_member_b = "|".join(ent_b["member_variant_ids"])

            res = _pk_compare(met_a, met_b)
            if res["winner"] == "A":
                win[eid_a] += 1
                loss[eid_b] += 1
            elif res["winner"] == "B":
                win[eid_b] += 1
                loss[eid_a] += 1
            else:
                tie_count[eid_a] += 1
                tie_count[eid_b] += 1

            pk_logs.append({
                "sample_id": sampleid,
                "PK_TierGroup": "+".join(str(x) for x in sorted(tier_set)),
                "A_entity_id": meta_a["entity_id"],
                "B_entity_id": meta_b["entity_id"],
                "winner": res["winner"],
                "tie_breaker": res["tie_breaker"],
            })

    copeland_score = {eid: win[eid] - loss[eid] for eid in ent_ids}

    ordered_entities = sorted(
        ent_ids,
        key=lambda eid: (
            -copeland_score[eid],
            -win[eid],
            loss[eid],
            entity_rank_for_sort.get(eid, np.inf),
            eid,
        ),
    )

    rows = []
    for entity_rank, eid in enumerate(ordered_entities, start=1):
        entity = entity_by_id[eid]
        member_ids = entity_member_order[eid]
        for within_rank, vid in enumerate(member_ids, start=1):
            source_row = variant_rows[vid]
            rows.append({
                "geneSymbol": source_row.get("geneSymbol", ""),
                "varId": vid,
                "PairWiseScore": copeland_score[eid],
                "PairWiseWins": win[eid],
                "PairWiseLosses": loss[eid],
                "PairWiseTies": tie_count[eid],
                "PairWiseEntityRank": entity_rank,
                "PairWiseWithinEntityRank": within_rank,
                "pairwise_entity_id": eid,
                "pairwise_entity_type": entity["entity_type"],
                "compound_het_group_id": entity["compound_het_group_id"],
            })

    res_df = pd.DataFrame(rows)
    pk_log_df = pd.DataFrame(pk_logs)
    return res_df, pk_log_df


def _prompt_paths(prompt_dir, keys):
    """
    One prompt file per key, blank where none was written.

    The directory is listed once and matched in memory rather than stat'ed per
    row: the candidate table carries one row per transcript, so the same gene
    or variant repeats many times over.
    """
    prompt_dir = Path(prompt_dir)
    keys = keys.astype(str)
    if not prompt_dir.is_dir():
        return pd.Series([""] * len(keys), index=keys.index)
    present = {p.name for p in prompt_dir.iterdir() if p.is_file()}
    return keys.map(lambda k: str(prompt_dir / f"{k}.txt")
                    if f"{k}.txt" in present else "")

# ============================================================
# Per-sample review worker
# ============================================================

def _review_one_sample(sample_id, candidates_path, work_dir, fa,
                       database_res, database_prompt_dir, output_dir,
                       analysis_name, sample_has_rna=False,
                       clinvar_varids=None, trio_annotation_path=None,
                       overwrite=False):
    """
    Review one sample's variants: load all agent outputs, classify Tier,
    detect compound het, run pairwise comparison, write final CSV.

    The DNA agent readings are per variant and per gene and are shared across
    analyses; everything downstream of the candidate list is not, so the RNA
    agent outputs and the report itself sit under the analysis folder.
    """
    output_csv = analysis_subdir(output_dir, analysis_name) / f"{sample_id}.csv"
    if output_csv.exists() and not overwrite:
        return 1
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    work_dir = Path(work_dir)
    candidates_path = Path(candidates_path)

    # Build per-sample agent paths from RareCollab work dir structure
    input_root_phenotype = work_dir / "Agents" / "Phenotype" / "AgentEvaluation"
    input_root_insilico = work_dir / "Agents" / "InSilico" / "AgentEvaluation"
    input_root_rna = analysis_subdir(work_dir / "Agents" / "RNA", analysis_name)

    sub_hpo_path = input_root_phenotype / "HPO_Agent" / sample_id
    sub_omim_path = input_root_phenotype / "OMIM_Agent" / sample_id
    sub_lit_path = input_root_phenotype / "Literature_Agent" / sample_id
    sub_insilico_path = input_root_insilico / sample_id
    sub_rna_genelevel_path = input_root_rna / "GeneLevelEval" / sample_id
    sub_rna_varlevel_path = input_root_rna / "VariantLevelEval" / sample_id

    # Load data
    data = pd.read_feather(candidates_path).reset_index(drop=True)
    # Prompt paths, so the exact text each agent was given is recoverable from
    # the row. Paths rather than the text: a prompt runs to several kilobytes
    # and carries newlines and quotes, which is three ways to make a CSV
    # unreadable, and nobody sorts or filters on a prompt. Whoever needs the
    # text - the results viewer, an audit - reads the file.
    gene_keys = data["geneSymbol"]
    var_keys = data["varId"]
    for column, directory, keys in (
        ("Database_Prompt_Path", database_prompt_dir, var_keys),
        ("Insilico_Prompt_Path", input_root_insilico / "Prompt" / sample_id, var_keys),
        ("HPO_Prompt_Path", input_root_phenotype / "HPO_Agent" / "Prompt" / sample_id, gene_keys),
        ("OMIM_Prompt_Path", input_root_phenotype / "OMIM_Agent" / "Prompt" / sample_id, gene_keys),
        ("Literature_Prompt_Path", input_root_phenotype / "Literature_Agent" / "Prompt" / sample_id, gene_keys),
        ("RNA_GeneLevel_Prompt_Path", input_root_rna / "Prompt_Gene" / sample_id, gene_keys),
        ("RNA_VarLevel_Prompt_Path",  input_root_rna / "Prompt_Variant" / sample_id, gene_keys.astype(str) + "_VarId_" + var_keys.astype(str)),
    ):
        data[column] = _prompt_paths(directory, keys)

    HPO_res = load_LLM_res(sub_hpo_path, model_type='HPO', candidate_type='geneSymbol')
    OMIM_res = load_LLM_res(sub_omim_path, model_type='OMIM', candidate_type='geneSymbol')
    Lit_res = load_LLM_res(sub_lit_path, model_type='Literature', candidate_type='geneSymbol')
    Insilico_res = load_LLM_res(sub_insilico_path, model_type='Insilico', candidate_type='varId')

    # RNA — preserve original behavior; load if available, else empty placeholder
    # RNA — preserve original behavior; load if available, else empty placeholder
    if sub_rna_genelevel_path.exists():
        RNA_gene_res = load_RNALLM_res(
            sub_rna_genelevel_path, model_type='RNA_GeneLevel', candidate_type='geneSymbol',
        )
    else:
        RNA_gene_res = pd.DataFrame(columns=[
            'geneSymbol', 'RNA_GeneLevel_Reasoning',
            'RNA_GeneLevel_Event', 'RNA_GeneLevel_Conclusion',
        ])

    if sub_rna_varlevel_path.exists():
        RNA_var_res = load_RNALLM_res(
            sub_rna_varlevel_path, model_type='RNA_VarLevel', candidate_type='geneSymbol_VarId',
        )
        RNA_var_res[['geneSymbol', 'varId']] = RNA_var_res['geneSymbol_VarId'].str.split(
            '_VarId_', n=1, expand=True,
        )
    else:
        RNA_var_res = pd.DataFrame(columns=[
            'geneSymbol_VarId', 'RNA_VarLevel_Reasoning',
            'RNA_VarLevel_Event', 'RNA_VarLevel_Conclusion',
            'geneSymbol', 'varId',
        ])
    
    AQ_path = input_root_rna / "AlleleQuantification" / f"{sample_id}.feather"
    aq_cols = ['ref_count_max', 'ref_count_mean', 'ref_count_min',
               'alt_count_max', 'alt_count_mean', 'alt_count_min']
    if AQ_path.exists():
        AlleleQuant = pd.read_feather(AQ_path).reset_index(drop=True)
        # Attached by position, not by varId: a variant appears once per
        # transcript, so varId is not unique and a merge would multiply rows.
        # That makes row order load-bearing, which is worth verifying rather
        # than trusting - a misalignment would attach one variant's read counts
        # to another with nothing to show for it.
        if (len(AlleleQuant) != len(data)
                or AlleleQuant["varId"].astype(str).tolist()
                != data["varId"].astype(str).tolist()):
            raise ValueError(
                f"{sample_id}: allele quantification is out of step with the "
                f"candidate table ({len(AlleleQuant)} vs {len(data)} rows). "
                f"Delete {AQ_path} and re-run RNAAgent.RunAgent."
            )
        AlleleQuant = AlleleQuant[aq_cols]
    else:
        AlleleQuant = pd.DataFrame(0.0, index=range(len(data)), columns=aq_cols)
    data = pd.concat([data, AlleleQuant], axis=1)

    # Merge agent results
    data = data.merge(database_res, on='varId', how='left')
    data = data.merge(HPO_res, on='geneSymbol', how='left')
    data = data.merge(OMIM_res, on='geneSymbol', how='left')
    data = data.merge(Lit_res, on='geneSymbol', how='left')
    data = data.merge(Insilico_res, on='varId', how='left')
    data = data.merge(RNA_gene_res, on='geneSymbol', how='left')
    data = data.merge(RNA_var_res, on=['varId', 'geneSymbol'], how='left')
    data = _merge_trio_annotation(data, trio_annotation_path)
    # Before the fillna below, while a missing answer is still NaN. After it,
    # every cause of a blank looks the same.
    lit_annotated, lit_with_abstracts = _literature_scope(work_dir)
    data = _fill_missing_labels(data, sample_has_rna, clinvar_varids,
                                lit_annotated, lit_with_abstracts)

    #Fill NA if RNA is not provided:
    string_default_cols = [
        'Database_Zygosity', 'Database_Conclusion',
        'HPO_Conclusion', 'OMIM_Conclusion', 'Literature_Conclusion',
        'Insilico_Conclusion',
        'RNA_GeneLevel_Conclusion', 'RNA_VarLevel_Conclusion',
        'evidence_rules',
        'HGVSc', 'HGVSp',
    ]
    for col in string_default_cols:
        if col in data.columns:
            data[col] = data[col].fillna("").astype(str)
    
    numeric_default_cols = [
        'ref_count_mean', 'ref_count_min', 'ref_count_max',
        'alt_count_mean', 'alt_count_min', 'alt_count_max',
        'cons_frameshift_variant',
    ]
    for col in numeric_default_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0)

    # Tandem repeats
    TandemRepeats = TandemRepeatDetection(data=data, fa=fa)
    data['has_repeat_motif'] = TandemRepeats['has_repeat_motif']

    # Tier classification flags
    data['rna_confirms_call_flag'] = True
    data.loc[(data['ref_count_mean'] > 20) & (data['alt_count_min'] == 0), 'rna_confirms_call_flag'] = False

    data['new_diseasegene_flag'] = True
    data.loc[
        (data['Literature_Conclusion'] == 'Not Fit') &
        (data['Database_Conclusion'].isin({'Neutral', 'Against'}) | data['Database_Conclusion'].isna()),
        'new_diseasegene_flag'
    ] = False

    data['omim_flag'] = True
    data.loc[data['OMIM_Conclusion'] == 'Impossible', 'omim_flag'] = False

    data['strong_nom_flag'] = True
    data.loc[data['evidence_rules'] == 'Compound Heterozygous (Compound Het)', 'strong_nom_flag'] = False
    data.loc[
        data['evidence_rules'].isin({
            'Strong RNA Evidence',
            'Strong RNA Evidence, Compound Heterozygous (Compound Het)',
        }) &
        (data['RNA_GeneLevel_Conclusion'] != 'Strong RNA Evidence') &
        (data['RNA_VarLevel_Conclusion'] != 'Strong RNA Evidence'),
        'strong_nom_flag'
    ] = False

    data['Tier'] = 2
    data.loc[
        data['rna_confirms_call_flag'] & (~data['has_repeat_motif']) &
        data['new_diseasegene_flag'] & data['omim_flag'] & data['strong_nom_flag'],
        'Tier'
    ] = 1

    data = data.sort_values(by=["Tier", "Diagnostic_Engine_Rank"], ascending=[True, True]).reset_index(drop=True)
    data['new_rank'] = range(1, len(data) + 1)

    # Compound het detection
    data['frame_shift'] = False
    data.loc[
        (data['cons_frameshift_variant'] == 1) & (data['HGVSp'].str.contains("Ter", na=False)),
        'frame_shift'
    ] = True

    data['find_compound_het'] = False
    data['partner'] = ''

    genehash = set()
    for i in range(len(data)):
        if data.loc[i, 'geneSymbol'] in genehash:
            continue
        genehash.add(data.loc[i, 'geneSymbol'])

        db_zyg = data.loc[i, 'Database_Zygosity']
        db_zyg_str = str(db_zyg) if pd.notna(db_zyg) else ""
        if ((data.loc[i, 'recessive'] == 1) |
            (db_zyg_str in {'compound_heterozygous', 'compound heterozygous'})) & \
            (data.loc[i, 'zyg'] == 1) & (db_zyg_str != 'heterozygous'):
            Enough_reads = False
            ratio_direction = 0
            ref_mean = data.loc[i, 'ref_count_mean']
            alt_mean = data.loc[i, 'alt_count_mean']
            if ref_mean >= 50 and alt_mean >= 50:
                Enough_reads = True
                ratio = ref_mean / alt_mean
                if ratio > 1.2:
                    ratio_direction = 1
                elif ratio < 0.8:
                    ratio_direction = -1

            het_candidates = data.loc[
                (data['geneSymbol'] == data.loc[i, 'geneSymbol']) & (data['varId'] != data.loc[i, 'varId']),
                ['varId', 'geneSymbol', 'Database_Conclusion',
                 'RNA_GeneLevel_Conclusion', 'RNA_VarLevel_Conclusion',
                 'frame_shift', 'new_rank', 'ref_count_mean', 'alt_count_mean']
            ]
            het_candidates = het_candidates.loc[
                het_candidates['Database_Conclusion'].isin({'Supporting', 'Convincing'}) |
                (het_candidates['RNA_GeneLevel_Conclusion'] == 'Strong RNA Evidence') |
                (het_candidates['RNA_VarLevel_Conclusion'] == 'Strong RNA Evidence') |
                het_candidates['frame_shift'] | (het_candidates['new_rank'] <= 50),
            ]
            if len(het_candidates) == 0:
                partner_varid = None
            else:
                partner_varid = None
                for candgene in het_candidates.itertuples(index=True):
                    if Enough_reads & (ratio_direction != 0) & \
                       (candgene.ref_count_mean >= 50) & (candgene.alt_count_mean >= 50):
                        candgene_ratio = candgene.ref_count_mean / candgene.alt_count_mean
                        if ratio_direction == 1 and candgene_ratio > 1.2:
                            continue
                        if ratio_direction == -1 and candgene_ratio < 0.8:
                            continue
                    partner_varid = candgene.varId
                    partner_j = candgene.Index
                    break
            if partner_varid:
                data.loc[i, 'find_compound_het'] = True
                data.loc[i, 'partner'] = partner_varid
                data.loc[partner_j, 'find_compound_het'] = True
                data.loc[partner_j, 'partner'] = data.loc[i, 'varId']
                data.loc[partner_j, 'Tier'] = data.loc[i, 'Tier']

    # Inheritance mismatch → Tier 3
    data['inheritance_match'] = 1
    for i in range(len(data)):
        db_zyg = data.loc[i, "Database_Zygosity"]
        db_zyg_str = str(db_zyg) if pd.notna(db_zyg) else ""
        zyg_ok = db_zyg_str in {"homozygous", "compound heterozygous", "compound_heterozygous"}
        if ((data.loc[i, 'zyg'] == 1) &
            (data.loc[i, 'Chromosome'] != 'chrX') &
            (not data.loc[i, 'find_compound_het']) &
            (zyg_ok | (data.loc[i, 'recessive'] == 1) & (data.loc[i, 'dominant'] == 0) &
            (db_zyg_str != 'heterozygous'))):
            data.loc[i, 'Tier'] = 3

    data = data.sort_values(by=["Tier", "Diagnostic_Engine_Rank"], ascending=[True, True]).reset_index(drop=True)

    # === Pairwise ===
    # PairWiseComp doesn't handle multi-gene-per-varId; dedup before passing,
    # then broadcast result back to all gene name variants.
    data_for_pw = data.drop_duplicates(subset=['geneSymbol', 'varId'], keep='first')
    PW_Res, _ = PairWiseComp(data_for_pw, tier=[1], sampleid=sample_id)

    # Broadcast: same varId always gets same PairWiseScore regardless of gene
    # (because PW_Res only has 1 row per varId due to dict-collapse upstream)
    if not PW_Res.empty:
        pw_by_varid = PW_Res.drop_duplicates('varId').drop(columns=['geneSymbol'])
        data = data.merge(pw_by_varid, on='varId', how='left')
    else:
        # No tier 1 variants — add empty PW columns
        for col in ['PairWiseScore', 'PairWiseWins', 'PairWiseLosses', 'PairWiseTies',
                    'PairWiseEntityRank', 'PairWiseWithinEntityRank',
                    'pairwise_entity_id', 'pairwise_entity_type', 'compound_het_group_id']:
            data[col] = np.nan

    data = data.sort_values(by=["Tier", "PairWiseScore"], ascending=[True, False]).reset_index(drop=True)
    # Atomic write
    tmp = output_dir / f".{output_csv.name}.tmp"
    data.to_csv(tmp, index=False)
    os.replace(tmp, output_csv)
    return 1


# ============================================================
# Public API
# ============================================================

def Review(samplesheet, work_dir, fasta_references, output_path, overwrite=False):
    """
    Integrate all agent outputs into a per-sample ranked CSV using
    Copeland pairwise voting (entity-level: handles compound het).

    Pipeline:
      1. Load reference genome (for tandem repeat detection).
      2. Load Database Agent results (variant-level, shared across samples).
      3. For each sample:
         - Load candidates, all per-sample agent results, RNA evidence (if any).
         - Classify variants into Tiers 1/2/3.
         - Detect compound heterozygous pairs.
         - Rank with Copeland pairwise voting.
         - Write per-sample CSV report to output_path.

    Args:
        samplesheet: Must contain sampleID, candidates_path, database_agent_root columns.
        work_dir: Pipeline work directory.
        references: AimReferences (uses .fasta from FastaReferences for tandem repeat detection).
            Caller passes fasta_references.fasta; see usage below.
        output_path: Directory to write per-sample CSV reports.
        overwrite: Re-run even if outputs exist.
    
    Returns:
        - Write per-sample CSV report to output_path.
        - Write RareCollabViewerInput.csv alongside them: one row per patient
          and analysis. A patient measured against two background cohorts has
          two reports, so they get two rows; analysis_name is left blank for
          the default analysis, which is every patient when no cohort was
          split.

    """
    work_dir = Path(work_dir)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    for col in ("candidates_path", "database_agent_root"):
        if col not in samplesheet.columns:
            raise ValueError(
                f"samplesheet missing '{col}' column. "
                f"Run upstream pipeline steps first."
            )

    # Load reference genome for tandem repeat detection
    reference_genome = Path(fasta_references.fasta) 
    if not reference_genome.exists():
        raise FileNotFoundError(f"Reference genome FASTA not found: {reference_genome}")
    fai = reference_genome.with_suffix(reference_genome.suffix + ".fai")
    if not fai.exists():
        raise FileNotFoundError(
            f"Missing FASTA index: {fai}. Run: samtools faidx {reference_genome}"
        )
    print(f"Loading reference genome: {reference_genome}")
    fa = pysam.FastaFile(str(reference_genome))

    # Load Database Agent results (shared across all samples — variant-level)
    db_agent_root = samplesheet["database_agent_root"].dropna().unique()
    if len(db_agent_root) == 0:
        raise ValueError("No database_agent_root in samplesheet. Run DatabaseAgent.RunAgent first.")
    input_root_database = Path(db_agent_root[0]) / "AgentEvaluation" / "json"
    database_prompt_dir = Path(db_agent_root[0]) / "AgentEvaluation" / "Prompt"
    print(f"Loading Database Agent results from {input_root_database}")
    database_res = load_DatabaseLLM_res(input_root_database)

    print(f"Reviewing {len(samplesheet)} row(s) for "
          f"{samplesheet['sampleID'].nunique()} patient(s) ...")
    pbar = tqdm(samplesheet.itertuples(index=True), total=len(samplesheet), desc="Reviewing Cases")
    ok = fail = 0
    for row in pbar:
        sample_id = row.sampleID
        pbar.set_postfix(sample=sample_id)
        try:
            _review_one_sample(
                sample_id=sample_id,
                candidates_path=row.candidates_path,
                work_dir=work_dir,
                fa=fa,
                database_res=database_res,
                database_prompt_dir=database_prompt_dir,
                output_dir=output_path,
                analysis_name=row_analysis(row),
                sample_has_rna=_has_rna_path(row),
                clinvar_varids=_clinvar_varids(row),
                trio_annotation_path=getattr(row, "trio_annotation_path", None),
                overwrite=overwrite,
            )
            ok += 1
        except Exception as e:
            fail += 1
            print(f"\n[ERROR] Review failed for {sample_id}: {type(e).__name__}: {e}")

    if fail > 0:
        raise RuntimeError(f"Review failed for {fail} sample(s).")

    # Update samplesheet with output path
    samplesheet = samplesheet.copy()
    samplesheet["integration_report_path"] = [
        str(analysis_subdir(output_path, row_analysis(row)) / f"{row.sampleID}.csv")
        for row in samplesheet.itertuples(index=False)]

    # The viewer shows the patient's phenotype next to their variants, so the
    # terms travel with the manifest instead of being resolved again there.
    hpo_terms = load_patient_hpo_terms(work_dir)

    manifest = pd.DataFrame({
        "patient_id": samplesheet["sampleID"].astype(str).to_numpy(),
        # LoadSamplesheet guarantees this column, but a caller who assembled
        # the samplesheet by hand may not have it.
        "sex": (samplesheet["sex"].astype(str).to_numpy()
                if "sex" in samplesheet.columns else "unknown"),
        # Blank rather than the default name: a user who never split their
        # cohort should see an empty column, not a word they never chose.
        # row_analysis reads a blank cell back as the default, so a manifest
        # fed back into the pipeline still resolves.
        "analysis_name": [
            "" if row_analysis(row) == DEFAULT_ANALYSIS else row_analysis(row)
            for row in samplesheet.itertuples(index=False)],
        "output_path": samplesheet["integration_report_path"].astype(str).to_numpy(),
        "hpo_terms": [
            hpo_terms.get(str(row.sampleID), "")
            for row in samplesheet.itertuples(index=False)],
    })
    manifest = manifest.loc[
        manifest["output_path"].map(lambda p: Path(p).is_file())
    ].reset_index(drop=True)

    manifest_path = output_path / "RareCollabViewerInput.csv"
    tmp = output_path / f".{manifest_path.name}.tmp"
    manifest.to_csv(tmp, index=False)
    os.replace(tmp, manifest_path)

    print(f"Viewer manifest: {manifest_path} ({len(manifest)} report(s) for "
          f"{manifest['patient_id'].nunique()} patient(s))")
    if len(manifest) < len(samplesheet):
        print(f"  WARNING: {len(samplesheet) - len(manifest)} sample(s) have no "
              f"report on disk and were left out")

    samplesheet_path = work_dir / "samplesheet_with_paths.csv"

    tmp = work_dir / ".samplesheet_with_paths.csv.tmp"
    samplesheet.to_csv(tmp, index=False)
    os.replace(tmp, samplesheet_path)
    print(f"Updated samplesheet: {samplesheet_path}")

    print("--Review DONE--\n")
    return samplesheet




def GenerateReports(samplesheet, report_path, work_dir, overwrite=False,
                    index_href="index.html"):
    """
    Render one HTML report per row of the samplesheet.

    Each page is self-contained: the CSV travels inside it as JSON, so the
    folder can be zipped and opened by someone with no access to this
    machine. Reports go in one flat folder because the index links to them
    by filename, and a patient measured against two background cohorts gets
    one report per analysis rather than one overwriting the other.

    Args:
        samplesheet: the samplesheet after Integration.Review, which is what
            carries integration_report_path.
        report_path: the folder to write into. The index belongs here too.
        work_dir:    where the pipeline ran, for the patient's HPO terms.
        index_href:  relative link back to the index, or None for no link.

    Returns:
        The samplesheet with a report_html_path column.
    """
    samplesheet = samplesheet.copy()
    report_path = Path(report_path)
    report_path.mkdir(parents=True, exist_ok=True)
    hpo_terms = load_patient_hpo_terms(work_dir)

    paths, done, skipped = {}, 0, []
    for row in tqdm(list(samplesheet.itertuples(index=False)),
                    desc="GENERATE REPORTS", unit="report"):
        csv_path = Path(getattr(row, "integration_report_path", "") or "")
        sid = str(row.sampleID)
        analysis = row_analysis(row)
        analysis = "" if analysis == DEFAULT_ANALYSIS else analysis
        # Distinct names per analysis: the folder is flat, so two analyses of
        # one patient would otherwise write over each other silently.
        stem = sid if not analysis else f"{sid}__{analysis}"
        html_path = report_path / f"{stem}.html"

        if not csv_path.is_file():
            # No path recorded: the column has to mean "this file is there".
            skipped.append(f"{stem} (no report CSV at {csv_path})")
            continue
        paths[(sid, analysis)] = str(html_path)
        if html_path.exists() and not overwrite:
            done += 1
            continue

        _rpt.render_report(
            csv_path=csv_path,
            html_path=html_path,
            sample_id=sid,
            patient={"sex": str(getattr(row, "sex", "unknown") or "unknown"),
                     "hpo_terms": _rpt.hpo_pairs(hpo_terms.get(sid, ""))},
            analysis_name=analysis,
            index_href=index_href,
        )
        done += 1

    samplesheet["report_html_path"] = [
        paths.get((str(r.sampleID),
                   "" if row_analysis(r) == DEFAULT_ANALYSIS else row_analysis(r)), "")
        for r in samplesheet.itertuples(index=False)]

    print(f"{done} report(s) in {report_path}")
    for s in skipped:
        print(f"  skipped: {s}")
    print("--Generate Reports DONE--")
    return samplesheet


def GenerateReportIndex(report_path, title="RareCollab reports",
                        index_name="index.html"):
    """
    Build the index over every report already sitting in a folder.

    Takes nothing but the folder. The summary each report carries in its own
    head is all this needs, so reports rendered on different machines, at
    different times, index exactly like reports rendered in one run - which
    is the point: a cohort split across instances is gathered by copying
    files, not by keeping a process alive.

    Args:
        report_path: the folder of .html reports. The index is written here.
        title:       heading for the index page.
        index_name:  the index's own filename, skipped when scanning.
    """
    report_path = Path(report_path)
    if not report_path.is_dir():
        raise NotADirectoryError(f"Report folder not found: {report_path}")

    summaries, unreadable = [], []
    for page in sorted(report_path.glob("*.html")):
        if page.name == index_name:
            continue
        s = _rpt.read_summary(page)
        if s is None:
            unreadable.append(page.name)
            continue
        # The filename is what the index links to, and a report may have been
        # renamed since it was written.
        s["file"] = page.name
        summaries.append(s)

    if not summaries:
        raise ValueError(
            f"No RareCollab reports found in {report_path}. Pages written by "
            f"GenerateReports carry a summary in their head; .html files from "
            f"anywhere else are ignored.")

    summaries.sort(key=lambda s: (str(s.get("sample_id", "")),
                                  str(s.get("analysis_name", ""))))
    out = report_path / index_name
    _rpt.render_index(summaries, out, title=title)

    print(f"Index with {len(summaries)} report(s) -> {out}")
    for name in unreadable:
        print(f"  ignored (no RareCollab summary): {name}")
    print("--Generate Report Index DONE--")
    return out