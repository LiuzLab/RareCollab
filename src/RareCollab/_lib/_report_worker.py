"""
Turn a RareCollab per-sample report CSV into a self-contained HTML page.

The page carries its own data: the CSV goes in as JSON, and nothing is
fetched at view time, so a folder of reports can be zipped and sent to a
collaborator who opens it offline.

A short summary of each report is written into the page's <head> as well.
The index builder reads only that, from the first kilobytes of each file,
so building an index over a folder of reports costs nothing and needs
neither the original CSVs nor the process that rendered them - reports
produced on different machines index the same way as reports produced in
one run.
"""

import html
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# How much of a report to read when only the summary is wanted. The summary
# sits in <head>; the variant data that follows can run to megabytes.
SUMMARY_READ_BYTES = 262_144

_SUMMARY_RE = re.compile(
    r'<script id="rc-summary" type="application/json">(.*?)</script>', re.S)


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------
# LLM evidence modules, in display order:
# (title, category tag or None, short label for the summary table,
#  conclusion column, reasoning column, [(extra column, label), ...])
EVIDENCE_MODULES = [
    ("Database",      "DNA",       "Database",    "Database_Conclusion",      "Database_Reasoning",      [("Database_Zygosity", "Database zygosity")]),
    ("In silico",     "DNA",       "In silico",   "Insilico_Conclusion",      "Insilico_Reasoning",      []),
    ("Gene level",    "RNA",       "RNA gene",    "RNA_GeneLevel_Conclusion", "RNA_GeneLevel_Reasoning", [("RNA_GeneLevel_Event", "Event")]),
    ("Variant level", "RNA",       "RNA variant", "RNA_VarLevel_Conclusion",  "RNA_VarLevel_Reasoning",  [("RNA_VarLevel_Event", "Event")]),
    ("HPO",           "Phenotype", "HPO",         "HPO_Conclusion",           "HPO_Reasoning",           []),
    ("OMIM",          "Phenotype", "OMIM",        "OMIM_Conclusion",          "OMIM_Reasoning",          []),
    ("Literature",    "Phenotype", "Literature",  "Literature_Conclusion",    "Literature_Reasoning",    []),
]

# Key-value blocks, after "Variant information" and before the evidence.
# Each field: (csv column, label, kind, tooltip); kind: "text" | "int" | "num"
# collapse_if_empty: start folded, titled "<name> - No information", when
# every value is empty, zero, or one of the section's empty_values.
DETAIL_SECTIONS = [
    {"name": "Gene information", "collapse_if_empty": False, "columns": [
        ("geneSymbol",           "Gene",    "text", None),
        ("gnomadGenePLI",        "pLI",     "num",  "gnomAD probability of LoF intolerance"),
        ("gnomadGeneOELof",      "LoF o/e", "num",  "gnomAD observed/expected LoF ratio"),
        ("gnomadGeneOELofUpper", "LOEUF",   "num",  "Upper bound of the LoF o/e 90% CI; lower = more constrained"),
    ]},
    # Placed before RNA: who transmitted a variant is usually the first thing
    # asked of a candidate, and for a patient with no relatives the whole
    # block folds away rather than explaining itself at length.
    {"name": "Family", "collapse_if_empty": True,
     # Shown on the block's own heading: the reading this block supports,
     # visible without opening it.
     "badge": "trio_origin",
     "empty_values": ["no_relatives", "not_annotated", "not_provided",
                      "no_relatives_supplied",
                      "no_trio_sheet_supplied_for_this_proband"],
     "columns": [
        # trio_origin is deliberately absent: it leads the Variant information
        # block as "Transmission", and this block is what it was read from.
        ("mother_state",    "Mother",          "text", "ref = called and does not carry; nc = not called; other = carries a different allele here"),
        ("mother_GT",       "Mother genotype", "text", "Recoded against this variant: 0 reference, 1 this allele, x another allele"),
        ("mother_DP",       "Mother depth",    "int",  None),
        ("mother_AD",       "Mother ref,alt",  "text", None),
        ("mother_affected", "Mother affected", "text", None),
        ("father_state",    "Father",          "text", None),
        ("father_GT",       "Father genotype", "text", None),
        ("father_DP",       "Father depth",    "int",  None),
        ("father_AD",       "Father ref,alt",  "text", None),
        ("father_affected", "Father affected", "text", None),
        ("sibling_sharing", "Siblings",        "sibs", "One per sibling supplied, with whether they carry this allele and whether they are affected"),
        ("trio_note",       "Caveats",         "list", "Why this reading may be weaker than it looks"),
    ]},
    {"name": "RNA", "collapse_if_empty": True, "columns": [
        ("Outrider_pValue",                    "OUTRIDER p",                 "num",  None),
        ("Outrider_padjust",                   "OUTRIDER p adj",             "num",  None),
        ("Outrider_zScore",                    "OUTRIDER z",                 "num",  None),
        ("Outrider_l2f",                       "OUTRIDER log2FC",            "num",  None),
        ("Outrider_rawcounts",                 "OUTRIDER raw counts",        "num",  None),
        ("Outrider_RawZscore",                 "OUTRIDER raw z",             "num",  None),
        ("Fraser_GenePvalue",                  "FRASER gene p",              "num",  None),
        ("Fraser_junction_start",              "FRASER junction start",      "int",  None),
        ("Fraser_junction_end",                "FRASER junction end",        "int",  None),
        ("Fraser_pvaluesBetaBinomial_jaccard", "FRASER p (Jaccard)",         "num",  None),
        ("Fraser_psi5",                        "FRASER psi5",                "num",  None),
        ("Fraser_psi3",                        "FRASER psi3",                "num",  None),
        ("Fraser_jaccard",                     "FRASER Jaccard",             "num",  None),
        ("Fraser_delta_jaccard",               "FRASER delta Jaccard",       "num",  None),
        ("Fraser_delta_psi5",                  "FRASER delta psi5",          "num",  None),
        ("Fraser_delta_psi3",                  "FRASER delta psi3",          "num",  None),
        ("Fraser_predictedMeans_jaccard",      "FRASER predicted mean",      "num",  None),
        ("Fraser_rawCountsJnonsplit",          "FRASER non-split reads",     "num",  None),
        ("Fraser_rawOtherCounts_psi5",         "FRASER other reads psi5",    "num",  None),
        ("Fraser_rawOtherCounts_psi3",         "FRASER other reads psi3",    "num",  None),
        ("Fraser_rawOtherCounts_jaccard",      "FRASER other reads Jaccard", "num",  None),
        ("ASE_REF",                            "ASE ref",                    "text", None),
        ("ASE_ALT",                            "ASE alt",                    "text", None),
        ("ASE_REF_COUNT",                      "ASE ref count",              "int",  None),
        ("ASE_ALT_COUNT",                      "ASE alt count",              "int",  None),
        ("ASE_ALT_RATIO",                      "ASE alt ratio",              "num",  "Fraction of RNA reads supporting ALT; 0.5 = balanced"),
        ("ASE_PVAL",                           "ASE p",                      "num",  None),
        ("IS_MAE",                             "Monoallelic expression",     "int",  None),
        ("ref_count_min",                      "Ref reads min",              "num",  None),
        ("ref_count_mean",                     "Ref reads mean",             "num",  None),
        ("ref_count_max",                      "Ref reads max",              "num",  None),
        ("alt_count_min",                      "Alt reads min",              "num",  None),
        ("alt_count_mean",                     "Alt reads mean",             "num",  None),
        ("alt_count_max",                      "Alt reads max",              "num",  None),
    ]},
]

HIDDEN_COLUMNS = []   # columns to drop from the blocks above


def column_layout():
    """The layout handed to the page."""
    return {
        "sections": [
            {"name": s["name"],
             "collapse_if_empty": s["collapse_if_empty"],
             "empty_values": s.get("empty_values", []),
             "badge": s.get("badge"),
             "columns": [{"key": k, "label": l, "kind": kind, "tip": tip}
                         for k, l, kind, tip in s["columns"]]}
            for s in DETAIL_SECTIONS],
        "evidence": [
            {"name": n, "category": cat, "short": short, "conclusion": c,
             "reasoning": r, "extra": [{"key": k, "label": l} for k, l in ex]}
            for n, cat, short, c, r, ex in EVIDENCE_MODULES],
        "hidden": HIDDEN_COLUMNS,
    }


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
def load_template(name):
    """
    Read one page template shipped with the package.

    Resolved from this file, not the working directory, for the same reason
    rscript_path is: the package runs from wherever it was installed. The
    templates sit beside _lib, hence the second .parent.
    """
    path = Path(__file__).resolve().parent.parent / "_html" / name
    if not path.exists():
        raise FileNotFoundError(
            f"Bundled page template missing: {path}\n"
            f"  The package was built without its data files. pyproject.toml "
            f"needs:\n    [tool.setuptools.package-data]\n"
            f'    "RareCollab._html" = ["*.html"]'
        )
    return path.read_text(encoding="utf-8")


def hpo_pairs(terms):
    """
    "HP:0000123|Seizure; HP:0000456|Ataxia" -> [["HP:0000123", "Seizure"], ...]

    load_patient_hpo_terms stores the patient's terms as one string per
    sample, which is what the viewer manifest wants. The page shows them as
    chips, so it wants the ID and the name apart.
    """
    out = []
    for item in str(terms or "").split(";"):
        item = item.strip()
        if item:
            hpo_id, _, name = item.partition("|")
            out.append([hpo_id.strip(), name.strip()])
    return out


def _embed_json(obj):
    """
    Serialise for a <script type="application/json"> block.

    '</' must not appear literally: the browser ends the script element at the
    first one, whatever it is nested inside.
    """
    return json.dumps(obj, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).replace("</", "<\\/")


def _py(v):
    """A numpy or pandas scalar as a plain Python value, NaN as None."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v.item() if hasattr(v, "item") else v


def _short_hgvs(v):
    """'ENSP00000324375.5:p.Gly302Ala' -> 'p.Gly302Ala'."""
    return None if v in (None, "-", "") else str(v).split(":", 1)[-1]


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def render_report(csv_path, html_path, sample_id, patient=None,
                  analysis_name="", index_href="index.html"):
    """
    Write one report, and return the summary also embedded in its head.

    Args:
        csv_path:      a per-sample CSV written by Integration.Review.
        html_path:     where the page goes.
        sample_id:     shown as the title.
        patient:       {"sex": ..., "hpo_terms": [[id, name], ...]}, the
                       sample-level facts the variant table does not carry.
        analysis_name: blank for the default analysis.
        index_href:    relative link back to the index, or None.
    """
    csv_path, html_path = Path(csv_path), Path(html_path)
    patient = dict(patient or {})
    patient.setdefault("sex", "unknown")
    patient.setdefault("hpo_terms", [])
    patient["analysis_name"] = analysis_name

    # Row order is kept: the CSV already carries RareCollab's final ranking.
    df = pd.read_csv(csv_path, low_memory=False).replace([np.inf, -np.inf], np.nan)
    table = json.loads(df.to_json(orient="split", index=False))

    def col(name, i=0):
        return _py(df[name].iloc[i]) if name in df.columns and len(df) > i else None

    ranks = (df["PairWiseEntityRank"] if "PairWiseEntityRank" in df.columns
             else pd.Series(np.arange(1, len(df) + 1)))
    best_rank = {}
    for gene, r, i in zip(df.get("geneSymbol", pd.Series(dtype=object)),
                          ranks, range(len(df))):
        if pd.isna(gene):
            continue
        r = int(r) if not pd.isna(r) else i + 1
        best_rank[gene] = min(r, best_rank.get(gene, r))

    chrom, pos, zyg = col("Chromosome"), col("Pos"), col("zyg")
    trio = col("trio_origin")
    summary = {
        "sample_id":     sample_id,
        "analysis_name": analysis_name,
        "file":          html_path.name,
        "sex":           patient["sex"],
        "n_hpo":         len(patient["hpo_terms"]),
        "hpo_terms":     patient["hpo_terms"],
        "n_variants":    int(len(df)),
        "top_gene":      col("geneSymbol"),
        "top_location":  f"{chrom}:{int(pos)}" if chrom is not None and pos is not None else None,
        "top_change":    _short_hgvs(col("HGVSp")) or _short_hgvs(col("HGVSc")),
        "top_zyg":       {0: "Unknown", 1: "Heterozygous", 2: "Homozygous"}.get(int(zyg)) if zyg is not None else None,
        # Left out when it carries no reading, so the index shows a
        # transmission badge only where one was actually determined.
        "top_trio":      trio if trio not in (None, "", "no_relatives",
                                              "not_annotated", "unresolved",
                                              "proband_uncalled") else None,
        "top_evidence":  [[short, col(concl)]
                          for _, _, short, concl, _, _ in EVIDENCE_MODULES
                          if concl in df.columns and col(concl) is not None],
        "genes":         sorted(best_rank.items(), key=lambda x: x[1]),
    }

    payload = {
        "sample_id":   sample_id,
        "generated":   datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source_name": f"{csv_path.parent.name}/{csv_path.name}",
        "index_href":  index_href,
        "patient":     patient,
        "columns":     table["columns"],
        "data":        table["data"],
        "layout":      column_layout(),
    }

    page = (load_template("report.html")
            .replace("__TITLE__", html.escape(f"{sample_id} | RareCollab report"))
            .replace("__SUMMARY__", _embed_json(summary))
            .replace("__DATA__", _embed_json(payload)))
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(page, encoding="utf-8")
    return summary


def read_summary(html_path):
    """
    The summary block from a rendered report, or None if there is not one.

    Only the head of the file is read. The variant data below it can run to
    megabytes and holds nothing the index needs.
    """
    try:
        with open(html_path, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(SUMMARY_READ_BYTES)
    except OSError:
        return None
    m = _SUMMARY_RE.search(head)
    if not m:
        return None
    try:
        return json.loads(m.group(1).replace("<\\/", "</"))
    except json.JSONDecodeError:
        return None


def render_index(summaries, html_path, title="RareCollab reports"):
    """Write the page that links to every report in the same folder."""
    html_path = Path(html_path)
    payload = {
        "title":     title,
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "samples":   summaries,
    }
    page = (load_template("index.html")
            .replace("__TITLE__", html.escape(title))
            .replace("__DATA__", _embed_json(payload)))
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(page, encoding="utf-8")
