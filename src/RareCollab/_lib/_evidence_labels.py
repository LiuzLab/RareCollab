"""
The labels that stand in for an agent's answer when no answer was produced.

An empty cell in the final table has several unrelated causes - the agent had
nothing to work from, it deliberately chose not to ask the model, the input
was never supplied, or the call failed - and they all read identically to
whoever opens the CSV. These give each cause a name.

Every label here is inert downstream, and that is load-bearing. Each flag and
score in Integration either tests for a specific string ('Strong RNA
Evidence', 'Not Fit', 'Impossible', 'Supporting', 'Convincing') or looks the
label up in a score table that defaults to zero, so a label matching none of
those behaves exactly like the blank it replaces. Anything added here has to
keep that property, or it will silently move variants between tiers.
"""

import pandas as pd


# ---- labels -------------------------------------------------------------

NOT_PROVIDED  = "Not Provided"        # the input was never supplied
NO_RESULTS    = "No RNA Results"      # supplied, but this stage produced none
NOT_EVALUATED = "Not Evaluated"       # present, but below the bar to ask the model
NO_CLINVAR    = "No ClinVar Record"   # the variant is absent from ClinVar
FAILED        = "Evaluation Failed"   # should have been evaluated, and was not
NO_INFORMATION = "No Information"     # nothing found, or the lookup did not complete
NOT_SEARCHED  = "Not Searched"        # outside this agent's scope by design

# ---- thresholds, named once ---------------------------------------------

INSILICO_RANK_MAX = 100   # InSilicoAgent reviews this many variants per sample
FRASER_P_MAX      = 0.1   # junction-level and gene-level splicing
OUTRIDER_Z_MIN    = 1.5   # absolute z
ASE_P_MAX         = 0.1

# Which columns each RNA reading actually depends on. A sample can have one
# and not the other: ASE runs per sample, while FRASER and OUTRIDER need a
# background cohort, so a case with a BAM but no usable cohort has allelic
# data and nothing else.
RNA_GENE_COLS    = ["Outrider_zScore", "Fraser_GenePvalue"]
RNA_VARIANT_COLS = ["Fraser_pvaluesBetaBinomial_jaccard", "ASE_PVAL"]


def rna_flags(df):
    """
    The four RNA significance predicates, as a frame aligned to df.

    Returned rather than written onto df so Integration can ask the question
    without adding four columns to the report. RNAAgent decides what to
    evaluate from these; Integration decides what a missing answer meant. The
    two have to agree, and they only agree reliably with one copy of the rule.
    """
    return pd.DataFrame({
        "Is_Splicing_variant": df["Fraser_pvaluesBetaBinomial_jaccard"] <= FRASER_P_MAX,
        "Is_Splicing_gene":    df["Fraser_GenePvalue"] <= FRASER_P_MAX,
        "Is_outlier":          df["Outrider_zScore"].abs() >= OUTRIDER_Z_MIN,
        "Is_ASE":              df["ASE_PVAL"] <= ASE_P_MAX,
    }, index=df.index)


def _num(value, digits=3):
    """A number for a human to read, or 'n/a' where there was none."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}g}"


# ---- reasons ------------------------------------------------------------
#
# Each says both what happened mechanically and what it means. "Not evaluated"
# on its own reads as "not measured", and in a clinical report those are
# opposite conclusions.

def insilico_reason(rank):
    return (f"Not evaluated: this variant ranks {_num(rank, 6)} by the MoE "
            f"in-silico model, outside the top {INSILICO_RANK_MAX} reviewed "
            f"for this sample, so its prediction scores were not submitted "
            f"for assessment. This is a coverage limit, not evidence against "
            f"the variant.")


def clinvar_reason():
    return ("No submission found in ClinVar for this variant, so there was no "
            "submitter evidence to assess. Absence from ClinVar is common for "
            "rare variants and is not evidence against pathogenicity.")


def rna_gene_reason(z, gene_p):
    return (f"Not evaluated: neither gene-level threshold was met - OUTRIDER "
            f"|z| = {_num(z)} (< {OUTRIDER_Z_MIN}) and FRASER gene-level "
            f"p = {_num(gene_p)} (> {FRASER_P_MAX}). RNA was measured for "
            f"this sample; no aberrant expression or splicing was detected at "
            f"this gene.")


def rna_variant_reason(junction_p, ase_p):
    return (f"Not evaluated: neither variant-level threshold was met - FRASER "
            f"junction p = {_num(junction_p)} (> {FRASER_P_MAX}) and ASE "
            f"p = {_num(ase_p)} (> {ASE_P_MAX}). RNA was measured for this "
            f"sample; no splicing or allelic-imbalance signal was detected at "
            f"this variant.")


def rna_absent_reason(level):
    sources = ("expression (OUTRIDER) and gene-level splicing (FRASER)"
               if level == "gene"
               else "junction-level splicing (FRASER) and allele-specific "
                    "expression")
    return (f"No RNA data for this sample: no {sources} results are "
            f"available, so no RNA assessment was possible.")


def rna_no_results_reason(level):
    sources = ("expression (OUTRIDER) or gene-level splicing (FRASER)"
               if level == "gene"
               else "junction-level splicing (FRASER) or allele-specific "
                    "expression")
    return (f"RNA was supplied for this sample, but no {sources} results "
            f"reached this variant table. The cohort methods may not have "
            f"produced output; this is not a negative finding.")


def failed_reason(agent):
    return (f"The {agent} agent should have evaluated this entry but produced "
            f"no result. The model call or its parsing failed; this is a "
            f"pipeline gap, not a negative finding.")

def database_failed_reason():
    return ("No ClinVar assessment was produced for this variant although it "
            "is listed in the reference ClinVar table. The likeliest cause is "
            "that the table is older than ClinVar itself and the record has "
            "since been withdrawn or merged - the fetch then returns an empty "
            "result that no retry will fix. A failed network call or a failed "
            "model call looks the same from here. Either way this is not a "
            "negative finding about the variant.")

def no_information_reason(agent, source):
    return (f"No {source} was available for this gene, so the {agent} agent "
            f"produced no assessment. Either the source holds nothing for it "
            f"or the lookup did not complete; the two are not distinguishable "
            f"from the report alone.")

def not_searched_reason():
    return ("Not searched: the Literature agent covers only genes with no HPO "
            "phenotype annotation - the candidate novel disease genes - and "
            "this gene is already annotated there. The absence of a literature "
            "assessment says nothing about the gene.")