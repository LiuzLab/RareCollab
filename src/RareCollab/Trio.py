"""
Annotate a proband's candidate variants with what their relatives carried.

Runs between DiagnosticEngine and Integration: it needs the candidate list,
and Integration needs its output. Relatives are read for genotypes only and
are never analysed as cases, which is why they come from their own sheet.

This module writes observations. Whether an observation fits the gene's
inheritance model is decided in Integration, which is where the OMIM
inheritance flags and the compound-heterozygous groups exist.
"""

from pathlib import Path
from tqdm import tqdm
import pandas as pd
from ._lib import _trio_worker as _tw


def AnnotateRelatives(samplesheet, trio_sheet, work_dir, ref_ver,
                      min_dp=10, overwrite=False):
    """
    Read every proband's relatives and record what they carried.

    Args:
        samplesheet: the main samplesheet, after candidate detection.
        trio_sheet:  the family sheet from Setup.LoadTrioSheet, or None.
        work_dir:    results go to <work_dir>/Trio/<sampleID>.feather.
        ref_ver:     hg19 or hg38. Also checked against each relative's VCF
                     header, since a build mismatch would otherwise make
                     every variant look de novo without a word of warning.
        min_dp:      depth below which a reference call stops counting as
                     evidence that a relative does not carry the variant.

    Returns:
        The samplesheet with a trio_annotation_path column. Probands without
        relatives get a file too, carrying no_relatives, so the columns exist
        for every patient and a blank never has to be guessed at.
    """
    samplesheet = samplesheet.copy()
    out_dir = Path(work_dir) / "Trio"
    out_dir.mkdir(parents=True, exist_ok=True)

    if trio_sheet is None:
        trio_sheet = pd.DataFrame(
            columns=["probandID", "relation", "sampleID", "vcf_path",
                     "sex", "affected"])

    paths, seen = {}, {}
    rows = samplesheet.drop_duplicates("sampleID")
    for row in tqdm(list(rows.itertuples(index=False)),
                    desc="TRIO ANNOTATION", unit="sample"):
        sid = str(row.sampleID)
        out_path = out_dir / f"{sid}.feather"
        paths[sid] = str(out_path)
        if out_path.exists() and not overwrite:
            continue

        cand = pd.read_feather(row.candidates_path).drop_duplicates("varId")
        var_ids = list(cand["varId"].astype(str))
        zyg = dict(zip(cand["varId"].astype(str), cand["zyg"]))

        relatives = trio_sheet[trio_sheet["probandID"] == sid]
        sex = str(getattr(row, "sex", "unknown") or "unknown").lower()

        if relatives.empty:
            ann = pd.DataFrame({
                "varId": var_ids,
                "trio_origin": "no_relatives",
                "trio_note": "no_relatives_supplied",
                "sibling_sharing": "",
                "mother_GT": "", "mother_state": "nc", "mother_DP": "",
                "mother_AD": "", "mother_affected": "not_provided",
                "father_GT": "", "father_state": "nc", "father_DP": "",
                "father_AD": "", "father_affected": "not_provided",
            })
        else:
            ann = _tw.annotate_proband(
                var_ids=var_ids, zyg_by_var=zyg, proband_sex=sex,
                relatives=relatives, ref_ver=ref_ver, min_dp=min_dp)

        ann.reset_index(drop=True).to_feather(out_path)
        seen[sid] = ann["trio_origin"].value_counts().to_dict()

    samplesheet["trio_annotation_path"] = \
        samplesheet["sampleID"].astype(str).map(paths)

    for sid, counts in seen.items():
        top = ", ".join(f"{k}={v}" for k, v in
                        sorted(counts.items(), key=lambda kv: -kv[1])[:4])
        print(f"  {sid}: {top}")

    print("--Trio Annotation DONE--")
    return samplesheet