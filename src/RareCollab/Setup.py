#!/usr/bin/env python
# coding: utf-8

import os
import re
import sys
import shutil
import subprocess
import tempfile
import time
import requests
import signal
from pathlib import Path

import pandas as pd

from ._lib._references import (
    AimReferences, PhrankReferences, OmimReferences,
    GnomadReferences, VepReferences, SingularityImages,
    FastaReferences, RareCollabReferences,
)
from ._lib._cpu import get_available_cpus as _get_available_cpus
        
def RecommendWorkerConfig(samplesheet):
    """
    Auto-recommend parallelism settings based on available CPUs and number of
    samples. Returns a dict you can splat into GENERATE_SINGLETON_FEATURES.
    """
    n_cpus = _get_available_cpus()
    n_samples = len(samplesheet)

    split_workers = min(n_samples, n_cpus, 12)
    vep_fork = 12
    vep_workers = max(1, min(n_samples, 2*n_cpus // vep_fork))
    hpo_workers = min(n_samples, n_cpus, 12)
    modules_workers = min(n_cpus, 24)

    phrank_workers = min(n_samples, n_cpus, 12)
    tier_workers = min(n_cpus, 24)
    join_phrank_workers = min(n_cpus, 24)
    merge_workers = min(n_samples, n_cpus, 12)
    vartogene_workers = min(n_samples, n_cpus, 12)

    #--------------------------------------------------
    candidates_workers = min(n_samples, n_cpus, 12)
    database_clinvar_filter_workers = min(n_samples, n_cpus, 12)

    return {
        "split_workers": split_workers,
        "vep_workers": vep_workers,
        "vep_fork": vep_fork,
        "vep_buffer_size": 5000,
        "hpo_workers": hpo_workers,
        "modules_workers": modules_workers,
        "phrank_workers": phrank_workers,
        "tier_workers": tier_workers,
        "join_phrank_workers": join_phrank_workers,
        "merge_workers": merge_workers,
        "vartogene_workers": vartogene_workers,
        "candidates_workers": candidates_workers,
        "database_clinvar_filter_workers": database_clinvar_filter_workers,
    }

def PrepareSingularityImages(ref_dir, include_ollama=True):
    """
    Pull/build Singularity images. The cache directory is persistent across
    batches; place it next to the reference bundle (e.g. ref_dir/singularity_cache).
    """
    if not CheckRequiredTools(mute = True):
        print("\nSingularity image preparation stopped because required tools are missing.")
        return

    singularity_bin = _container_exec()
    if singularity_bin:
        # singularity layout: <prefix>/bin/singularity  ->  <prefix>/var/singularity/mnt/session
        sing_prefix = Path(singularity_bin).resolve().parent.parent
        session_dir = sing_prefix / "var" / "singularity" / "mnt" / "session"
        session_dir.mkdir(parents=True, exist_ok=True)
        for sub in ["container", "final", "overlay", "source"]:
            (sing_prefix / "var" / "singularity" / "mnt" / sub).mkdir(parents=True, exist_ok=True)

    cache_dir = Path(ref_dir) / "singularity_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # name -> (docker URI, local sif filename)
    images = {
        "vep": ("docker://ensemblorg/ensembl-vep:release_104.3", "vep.sif"),
    }
    if include_ollama:
        images["ollama"] = (OLLAMA_CONTAINER, "ollama.sif")

    results = {}

    print("Checking and preparing Singularity images ...")
    for name, (docker_uri, sif_name) in images.items():
        sif_path = cache_dir / sif_name

        if sif_path.exists():
            print(f"  [{name}] Found cached image: {sif_path}")
            results[name] = sif_path
            continue

        print(f"  [{name}] Pulling {docker_uri} -> {sif_path}")
        tmp_name = f"{sif_name}.partial"
        tmp_sif = cache_dir / tmp_name
        if tmp_sif.exists():
            tmp_sif.unlink()

        try:
            subprocess.run(
                [singularity_bin, "pull", "--name", tmp_name, docker_uri],
                check=True,
                cwd=str(cache_dir),
            )
        except subprocess.CalledProcessError as e:
            if tmp_sif.exists():
                tmp_sif.unlink()
            raise RuntimeError(
                f"Failed to pull Singularity image '{name}' from {docker_uri}.\n"
                f"  Make sure Docker Hub is reachable and you are not behind a strict firewall.\n"
                f"  Original error: {e}"
            )

        if not tmp_sif.exists():
            raise RuntimeError(
                f"Singularity pull for '{name}' reported success but produced no .sif file: {tmp_sif}"
            )

        tmp_sif.rename(sif_path)
        print(f"  [{name}] Done: {sif_path}")
        results[name] = sif_path

    print("\nAll Singularity images are ready.")
    return SingularityImages(vep=results["vep"], ollama=results.get("ollama"))
    
def _validate_reference_inputs(references):
    required_paths = [
        references.chrmap_file,
        references.ensembl_to_location_file,
        references.ensembl_to_symbol_file,

        references.ref_annot_dir,
        references.ref_var_tier_dir,
        references.ref_merge_expand_dir,
        references.ref_mod5_diffusion_dir,

        references.phrank.dagfile,
        references.phrank.disease_annotation,
        references.phrank.gene_annotation,
        references.phrank.disease_gene,

        references.omim.omim_hgmd_phen,
        references.omim.omim_obo,
        references.omim.omim_genemap2,
        references.omim.omim_pheno,

        references.gnomad.genome_vcf,
        references.gnomad.genome_tbi,
        references.gnomad.exome_vcf,
        references.gnomad.exome_tbi,

        references.vep.cache_dir,
        references.vep.plugins_dir,
        references.vep.custom_gnomad,
        references.vep.custom_clinvar,
        references.vep.custom_hgmd,
        references.vep.plugin_revel,
        references.vep.plugin_spliceai_snv,
        references.vep.plugin_spliceai_indel,
        references.vep.plugin_cadd,
        references.vep.plugin_dbnsfp,

        references.rarecollab.gencode_annot,
        references.rarecollab.mane_transcript,
        references.rarecollab.moe_model,
        references.rarecollab.clinvar_feather, 
        references.rarecollab.omim_disease,
        references.rarecollab.hpo_lib,
        references.rarecollab.hpo_genes,
    ]

    missing = [path for path in required_paths if not path.exists()]

    if not references.vep.index_files:
        missing.append(references.vep.cache_dir / "*.tbi")

    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Missing required AIM reference dependency paths:\n"
            f"{missing_text}"
        )

def ResolveReferenceInputs(ref_dir, ref_ver):
    ref_dir = Path(ref_dir)
    aim_bin_dir = Path(__file__).parent / "_aim_bin"

    if ref_ver not in {"hg19", "hg38"}:
        raise ValueError(f"Unsupported ref_ver: {ref_ver}. Expected 'hg19' or 'hg38'.")

    if not ref_dir.exists():
        raise FileNotFoundError(f"Reference directory does not exist: {ref_dir}")

    if not ref_dir.is_dir():
        raise NotADirectoryError(f"Reference path is not a directory: {ref_dir}")

    ref_assembly = "grch37" if ref_ver == "hg19" else "grch38"

    if ref_ver == "hg19":
        vep_gnomad_name = "gnomad.genomes.r2.1.sites.grch37_noVEP.vcf.gz"
        vep_cadd_name = "hg19_whole_genome_SNVs.tsv.gz"
        vep_dbnsfp_name = "dbNSFP4.3a_grch37.gz"
        vep_revel_name = "new_tabbed_revel.tsv.gz"
    else:
        vep_gnomad_name = "gnomad.genomes.GRCh38.v3.1.2.sites.vcf.gz"
        vep_cadd_name = "hg38_whole_genome_SNV.tsv.gz"
        vep_dbnsfp_name = "dbNSFP4.1a_grch38.gz"
        vep_revel_name = "new_tabbed_revel_grch38.tsv.gz"

    vep_ref_dir = ref_dir / "vep" / ref_ver

    references = AimReferences(
        chrmap_file=ref_dir / "bcf_annotate" / "chrmap.txt",
        ensembl_to_location_file=ref_dir / "phrank" / ref_ver / f"{ref_assembly}_symbol_to_location.txt",
        ensembl_to_symbol_file=ref_dir / "phrank" / ref_ver / "ensembl_to_symbol.txt",

        ref_annot_dir=ref_dir / "annotate",
        ref_var_tier_dir=ref_dir / "var_tier",
        ref_merge_expand_dir=ref_dir / "merge_expand",
        ref_mod5_diffusion_dir=ref_dir / "mod5_diffusion",

        phrank=PhrankReferences(
            dagfile=ref_dir / "phrank" / ref_ver / "child_to_parent.txt",
            disease_annotation=ref_dir / "phrank" / ref_ver / "disease_to_pheno.txt",
            gene_annotation=ref_dir / "phrank" / ref_ver / "gene_to_phenotype.txt",
            disease_gene=ref_dir / "phrank" / ref_ver / "disease_to_gene.txt",
        ),

        omim=OmimReferences(
            omim_hgmd_phen=ref_dir / "omim_annotate" / ref_ver / "HGMD_phen.tsv",
            omim_obo=ref_dir / "omim_annotate" / "hp.obo",
            omim_genemap2=ref_dir / "omim_annotate" / ref_ver / "genemap2_v2022.rds",
            omim_pheno=ref_dir / "omim_annotate" / ref_ver / "HPO_OMIM.tsv",
        ),

        gnomad=GnomadReferences(
            genome_vcf=ref_dir / "filter_vep" / ref_ver / f"gnomad.{ref_ver}.blacklist.genomes.vcf.gz",
            genome_tbi=ref_dir / "filter_vep" / ref_ver / f"gnomad.{ref_ver}.blacklist.genomes.vcf.gz.tbi",
            exome_vcf=ref_dir / "filter_vep" / ref_ver / f"gnomad.{ref_ver}.blacklist.exomes.vcf.gz",
            exome_tbi=ref_dir / "filter_vep" / ref_ver / f"gnomad.{ref_ver}.blacklist.exomes.vcf.gz.tbi",
        ),

        vep=VepReferences(
            cache_dir=vep_ref_dir,
            plugins_dir=vep_ref_dir / "Plugins",
            custom_gnomad=vep_ref_dir / vep_gnomad_name,
            custom_clinvar=vep_ref_dir / "clinvar_20220730.vcf.gz",
            custom_hgmd=vep_ref_dir / f"HGMD_Pro_2022.2_{ref_ver}.vcf.gz",
            plugin_revel=vep_ref_dir / vep_revel_name,
            plugin_spliceai_snv=vep_ref_dir / f"spliceai_scores.masked.snv.{ref_ver}.vcf.gz",
            plugin_spliceai_indel=vep_ref_dir / f"spliceai_scores.masked.indel.{ref_ver}.vcf.gz",
            plugin_cadd=vep_ref_dir / vep_cadd_name,
            plugin_dbnsfp=vep_ref_dir / vep_dbnsfp_name,
            index_files=tuple(sorted(vep_ref_dir.glob("*.tbi"))),
        ),

        rarecollab=RareCollabReferences(
            gencode_annot=ref_dir / "rarecollab" / f"gencode_annot_{ref_ver}.feather",
            gene_ranges=ref_dir / "rarecollab" / f"gene_ranges_{ref_ver}.tsv",
            mane_transcript=ref_dir / "rarecollab" / "mane_transcript.feather",
            moe_model=ref_dir / "rarecollab" / "MoE_finalized.pt",
            clinvar_feather=ref_dir / "rarecollab" / f"ClinVarVCF_{ref_ver}.feather",
            omim_disease=ref_dir / "rarecollab" / "OMIM_Disease_Description.tsv",
            hpo_lib=ref_dir / "rarecollab" / "hp.obo",
            hpo_genes=ref_dir / "rarecollab" / "HPO_genes_to_phenotype.txt",
            clingen_dosage=ref_dir / "rarecollab" / "ClinGen_Dosage_Info.csv",
        ),

        aim_bin_dir=aim_bin_dir
    )

    _validate_reference_inputs(references)

    return references

def CheckRequiredTools(need_rna=False, mute=False):
    """
    Check the command-line tools (and, if need_rna=True, the R + FRASER stack)
    that RareCollab needs, then print a single combined verdict.

    DNA tools are always checked. RNA tools are only checked when need_rna=True,
    because DNA-only analysis is valid but RNA-only is not (RNA must accompany
    DNA).

    RNA side only checks FRASER (OUTRIDER comes in as its dependency), and
    REQUIRES FRASER >= 1.99.0, i.e. FRASER 2.0. Older FRASER (1.x) produces a
    different output schema (different metrics/columns) that downstream code
    does not support, so an older FRASER is treated as NOT usable.

    When mute=True, nothing is printed at all; rely on the return value.

    Returns True only if everything that was checked is available (and, for
    FRASER, new enough), else False.
    """
    MIN_FRASER = "1.99.0"   # first FRASER 2.0 release

    dna_tools = {
        "samtools":    "conda install -y -c conda-forge -c bioconda samtools",
        "gatk":        "conda install -y -c conda-forge -c bioconda gatk4",
        "wget":        "conda install -y -c conda-forge wget",
        "gunzip":      "conda install -y -c conda-forge gzip",
        "file":        "conda install -y -c conda-forge file",
        "bgzip":       "conda install -y -c conda-forge -c bioconda htslib",
        "tabix":       "conda install -y -c conda-forge -c bioconda htslib",
        "bcftools":    "conda install -y -c conda-forge -c bioconda bcftools",
        "singularity": "conda install -y -c conda-forge singularityce",
    }
    # FRASER 2.0; installing it also pulls OUTRIDER in as a dependency.
    fraser_install = "conda install -y -c conda-forge -c bioconda bioconductor-fraser=2.2.0"

    if not mute:
        print("Python executable:", sys.executable)
        print("CONDA_PREFIX:", os.environ.get("CONDA_PREFIX"))
        print()

    # ================= DNA: command-line tools =================
    if not mute:
        print("=== DNA tools ===")
    dna_missing = {}
    for tool, cmd in dna_tools.items():
        path = shutil.which(tool)
        if path is None:
            dna_missing[tool] = cmd
            if not mute:
                print(f"{tool}: NOT FOUND")
        elif not mute:
            print(f"{tool}: {path}")
    dna_ok = not dna_missing
    if dna_ok and not mute:
        print("All DNA command-line tools are available.")

    # ================= RNA: R + FRASER (>= 2.0) =================
    rna_ok = None
    rna_missing = {}
    if need_rna:
        if not mute:
            print("\n=== RNA tools ===")
        rscript = shutil.which("Rscript")
        if rscript is None:
            if not mute:
                print("Rscript: NOT FOUND")
            rna_missing["R"] = "conda install -y -c conda-forge r-base=4.4"
            if not mute:
                print("FRASER: cannot verify (R missing)")
            rna_missing["FRASER"] = fraser_install
        else:
            if not mute:
                print(f"Rscript: {rscript}")
                # show R version too (FRASER 2.0 needs R >= 4.3)
                rv = subprocess.run(
                    [rscript, "-e", 'cat(as.character(getRversion()))'],
                    capture_output=True, text=True,
                )
                if rv.returncode == 0 and rv.stdout.strip():
                    print(f"R version: {rv.stdout.strip()}")

            # Ask R for FRASER status: MISSING / OLD:<ver> / OK:<ver>
            r_expr = (
                'if (!requireNamespace("FRASER", quietly=TRUE)) {'
                '  cat("MISSING")'
                '} else {'
                '  v <- packageVersion("FRASER");'
                f'  if (v >= numeric_version("{MIN_FRASER}")) cat("OK:", as.character(v), sep="")'
                '  else cat("OLD:", as.character(v), sep="")'
                '}'
            )
            out = subprocess.run([rscript, "-e", r_expr], capture_output=True, text=True)

            if out.returncode != 0:
                # Rscript itself errored - do NOT assume anything is installed
                if not mute:
                    print("FRASER: check FAILED (Rscript error)")
                    if out.stderr.strip():
                        print("  " + out.stderr.strip().splitlines()[-1])
                rna_missing["FRASER"] = fraser_install
            else:
                status = out.stdout.strip()
                if status.startswith("OK:"):
                    if not mute:
                        print(f"FRASER: {status[3:]}")
                elif status.startswith("OLD:"):
                    old_ver = status[4:]
                    if not mute:
                        print(f"FRASER: {old_ver} is too old (need >= {MIN_FRASER}, i.e. FRASER 2.0)")
                        print("  FRASER 1.x has a different output schema and is not supported.")
                    rna_missing["FRASER"] = fraser_install
                else:  # MISSING or anything unexpected
                    if not mute:
                        print("FRASER: NOT FOUND")
                    rna_missing["FRASER"] = fraser_install

        rna_ok = not rna_missing
        if rna_ok and not mute:
            print("All RNA tools are available.")

    # ================= install instructions for whatever is missing =================
    all_missing = {}
    all_missing.update({t: (c, "DNA") for t, c in dna_missing.items()})
    all_missing.update({t: (c, "RNA") for t, c in rna_missing.items()})
    if all_missing and not mute:
        print("\nSome required tools are missing.")
        print("Activate the same conda environment used by this Jupyter kernel:")
        conda_prefix = os.environ.get("CONDA_PREFIX")
        if conda_prefix:
            print(f"\n  conda activate {os.path.basename(conda_prefix)}")
        else:
            print("\n  conda activate <your_environment_name>")
        print("\nThen install the missing tools:")
        for tool, (cmd, kind) in all_missing.items():
            print(f"  # {tool} ({kind})")
            print(f"  {cmd}")
        print("\nAfter installation, restart the Jupyter kernel and run this check again.")

    # ================= combined verdict =================
    if not mute:
        print("\n=== Summary ===")
        if not need_rna:
            if dna_ok:
                print("DNA tools complete. DNA-only analysis is ready. (RNA not requested.)")
            else:
                print("DNA tools missing (see above). DNA is required for every analysis.")
        elif dna_ok and rna_ok:
            print("DNA and RNA tools both complete. Full DNA + RNA analysis is ready.")
        elif dna_ok and not rna_ok:
            print("DNA tools complete, but RNA tools are missing (see above).")
            print("You can still run DNA-only analysis now; install the RNA tools to enable RNA.")
        elif not dna_ok and rna_ok:
            print("RNA tools are present, but DNA tools are missing (see above).")
            print("RNA analysis requires DNA, so install the DNA tools before running anything.")
        else:
            print("Both DNA and RNA tools are missing (see above). Install both to proceed.")

    if not need_rna:
        return dna_ok
    return dna_ok and rna_ok

def BuildReferenceIndex(ref_ver, ref_dir):
    """
    Locate and validate the reference genome files, in both contig naming
    conventions.

    Two copies of the genome are needed, not one. GATK requires the reference,
    the BAM and the VCF to agree on contig names, and a BAM cannot be renamed
    cheaply - rewriting its header streams out a full copy, which for a cohort
    of a few hundred gigabytes is not an option. So the BAM's convention is
    authoritative and the reference is chosen to match it:

        fasta / fai / dict            Ensembl naming: 1, 2, X
        fasta_ucsc / fai_ucsc / ...   UCSC naming:    chr1, chr2, chrX

    Renaming one into the other would not work. Main chromosomes are the same
    sequence under both conventions, but scaffolds are not a prefix apart -
    Ensembl's KI270728.1 is UCSC's chr1_KI270728v1_random - so a mechanical
    rename produces contig names that exist in neither. Both copies therefore
    ship in the reference bundle.

    This function only checks; it does not download or build. The bundle is a
    maintained artefact, so a missing file means the bundle is incomplete or
    the path is wrong, and guessing at a repair would hide that.

    Args:
        ref_ver: 'hg19' or 'hg38'.
        ref_dir: root of the reference bundle.

    Returns:
        FastaReferences with all six paths.

    Raises:
        FileNotFoundError: listing every missing file at once, so the bundle
            can be fixed in one pass rather than one error at a time.
    """
    if ref_ver not in {"hg19", "hg38"}:
        raise ValueError(
            f"Unsupported ref_ver: {ref_ver}. Expected 'hg19' or 'hg38'."
        )

    ref_dir = Path(ref_dir)
    ensembl_dir = ref_dir / "ref_human_genome"
    ucsc_dir = ref_dir / "ref_human_genome_UCSC"

    paths = {
        "fasta":      ensembl_dir / f"final_{ref_ver}.fa",
        "fai":        ensembl_dir / f"final_{ref_ver}.fa.fai",
        "dict":       ensembl_dir / f"final_{ref_ver}.dict",
        "fasta_ucsc": ucsc_dir / f"final_{ref_ver}.fa",
        "fai_ucsc":   ucsc_dir / f"final_{ref_ver}.fa.fai",
        "dict_ucsc":  ucsc_dir / f"final_{ref_ver}.dict",
    }

    print("Checking reference genome files ...")

    missing = {name: p for name, p in paths.items() if not p.exists()}
    if missing:
        listed = "\n".join(f"  {name:12s} {p}" for name, p in missing.items())
        raise FileNotFoundError(
            f"{len(missing)} reference file(s) missing for {ref_ver}:\n{listed}\n\n"
            f"  Both naming conventions are required: GATK will not accept a "
            f"reference whose contig names differ from the BAM's, and the BAM "
            f"is the one thing too large to rewrite.\n"
            f"  The UCSC copy is the analysis set from\n"
            f"    https://hgdownload.soe.ucsc.edu/goldenPath/{ref_ver}/bigZips/"
            f"analysisSet/{ref_ver}.analysisSet.fa.gz\n"
            f"  indexed with `samtools faidx` and "
            f"`gatk CreateSequenceDictionary`."
        )

    # A .fai or .dict left over from an earlier FASTA is a real failure mode,
    # and GATK's complaint about it names neither file. Comparing contig counts
    # catches a mismatched pair without relying on modification times, which
    # copying a bundle around does not preserve reliably.
    for label, fai, dic in (("Ensembl", paths["fai"], paths["dict"]),
                            ("UCSC", paths["fai_ucsc"], paths["dict_ucsc"])):
        n_fai = sum(1 for _ in open(fai))
        n_dict = sum(1 for line in open(dic) if line.startswith("@SQ"))
        if n_fai != n_dict:
            raise ValueError(
                f"The {label} reference index and sequence dictionary disagree: "
                f"{fai.name} lists {n_fai} contig(s) but {dic.name} lists "
                f"{n_dict}.\n"
                f"  One of them was built from a different FASTA. Delete both "
                f"and regenerate with `samtools faidx` and "
                f"`gatk CreateSequenceDictionary`."
            )

    print("*Files Found*")
    print(f"  Ensembl naming: {paths['fasta']}")
    print(f"  UCSC naming:    {paths['fasta_ucsc']}")

    return FastaReferences(**paths)

def _ResolveRNAColumn(df, column):
    """
    Ensure `column` exists on df and holds only allowed, lowercased values.

    Column absent    -> created, filled with 'auto'.
    Blank / NA cell  -> 'auto', quietly (blank is a normal way to say "unknown").
    Anything else    -> 'auto' + a warning naming the offending rows.

    'auto' is resolved from the BAM later, during RNA preprocessing.
    """
    allowed_by_column = {
        "strand":    ("unstranded", "forward", "reverse", "auto"),
        "pairedEnd": ("yes", "no", "auto"),
    }
    allowed = allowed_by_column[column]

    if column not in df.columns:
        df[column] = "auto"
        print(f"No '{column}' column found; adding it with 'auto' for every sample.")
        return df

    values, bad = [], []
    for idx, raw in df[column].items():
        # NA check first: str(NaN) would give "nan" and warn on every blank row.
        text = "" if pd.isna(raw) else str(raw).strip().lower()
        if text == "":
            values.append("auto")
        elif text in allowed:
            values.append(text)
        else:
            bad.append(f"row {int(idx) + 2}: '{str(raw).strip()}'")
            values.append("auto")

    df[column] = values

    if bad:
        print(
            f"WARNING: invalid '{column}' value(s) -> {', '.join(bad)}\n"
            f"  These have been set to 'auto'. Allowed values: {' | '.join(allowed)}"
        )
    else:
        print(f"'{column}' column found; all values are valid.")

    return df


def LoadSamplesheet(csv_path, fulfill_empty_hpo=False):
    """
    Load and validate samplesheet.

    Required columns:
        - sampleID
        - vcf_path
        - hpo_path

    Optional column:
        - sex : male | female | unknown
            * column absent -> created and filled with 'unknown'.
          Blank or missing values become 'unknown'; anything else is an
          error. Needed only to interpret X and Y outside the
          pseudoautosomal regions, where a son's X comes from his mother
          alone, so without it those variants are reported as
          uninterpretable rather than guessed at.
        - rna_path
            * column absent            -> proceed without RNA.
            * column present, all empty -> read in, then drop the column.
            * column present, some empty -> keep as-is; empty rows mean the
              sample has no RNA file. Non-empty paths are validated to exist.

    Optional columns, only handled when rna_path is present:
        - strand    : unstranded | forward | reverse | auto
        - pairedEnd : yes | no | auto
      Case-insensitive. Missing columns are created and filled with 'auto';
      blank or invalid values become 'auto' (invalid ones with a warning).
      'auto' is resolved from the BAM later, during RNA preprocessing.

    If hpo_path exists:
        - validate HPO format.

    If hpo_path does not exist:
        - fulfill_empty_hpo=False: raise FileNotFoundError.
        - fulfill_empty_hpo=True: create the file and write HP:0000001.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Samplesheet not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError("Samplesheet is empty.")

    # Check column names
    required_cols = {"sampleID", "vcf_path", "hpo_path"}
    missing_cols = required_cols - set(df.columns)

    if missing_cols:
        raise ValueError(f"Samplesheet is missing required columns: {sorted(missing_cols)}")
    print("All required columns are found.")

    # Check empty sampleID
    empty_sample_mask = (df["sampleID"].isna() | (df["sampleID"].astype(str).str.strip() == ""))
    if empty_sample_mask.any():
        bad_rows = (df.index[empty_sample_mask] + 2).tolist()
        raise ValueError(f"Samplesheet contains empty sampleID values at rows: {bad_rows}")

    # Check sampleID filename safety
    sample_id_pattern = re.compile(r"^[A-Za-z0-9._-]+$")
    invalid_sample_mask = ~df["sampleID"].astype(str).str.strip().str.match(sample_id_pattern)
    if invalid_sample_mask.any():
        bad_entries = [{"row": int(idx + 2), "sampleID": str(df.loc[idx, "sampleID"]),} for idx in df.index[invalid_sample_mask]]
        raise ValueError(
            "Samplesheet contains invalid sampleID values.\n"
            "sampleID will be used as a directory and filename, so it may only contain:\n"
            "  letters A-Z/a-z, numbers 0-9, dot '.', underscore '_', and hyphen '-'.\n"
            f"Invalid entries: {bad_entries}"
        )

    print("All sampleID values are filename-safe.")

    # Check duplicated sampleID
    duplicated = df.loc[df["sampleID"].duplicated(), "sampleID"].tolist()
    if duplicated:
        raise ValueError(f"Samplesheet contains duplicated sampleID values: {duplicated}")
    print('No empty or duplicated sample ID')

    # ---- Optional sex column ----
    # Created when absent, the way strand and pairedEnd are, so everything
    # downstream can rely on the column existing. Absence is announced rather
    # than rejected: a user with no family data loses nothing by it, while one
    # who does needs telling what it costs them.
    SEXES = {"male", "female", "unknown"}
    if "sex" not in df.columns:
        df["sex"] = "unknown"
        print("No sex column found; all samples treated as sex=unknown. "
              "Variants on X and Y outside the pseudoautosomal regions cannot "
              "be interpreted without it - add a sex column with "
              "male / female / unknown to enable them.")
    else:
        df["sex"] = df["sex"].fillna("unknown").astype(str).str.strip().str.lower()
        df.loc[df["sex"] == "", "sex"] = "unknown"
        bad_sex = ~df["sex"].isin(SEXES)
        if bad_sex.any():
            bad_rows = (df.index[bad_sex] + 2).tolist()
            raise ValueError(
                f"Samplesheet has unrecognised sex values at rows {bad_rows}: "
                f"{sorted(set(df.loc[bad_sex, 'sex']))}. "
                f"Use one of {sorted(SEXES)}.")
        n_unknown = int((df["sex"] == "unknown").sum())
        if n_unknown:
            print(f"  {n_unknown} sample(s) with sex=unknown; their variants "
                  f"on X and Y outside the pseudoautosomal regions will be "
                  f"reported as uninterpretable")

    # ---- Optional rna_path column ----
    has_rna_col = "rna_path" in df.columns
    if has_rna_col:
        rna_empty_mask = df["rna_path"].isna() | (df["rna_path"].astype(str).str.strip() == "")
        if rna_empty_mask.all():
            print("rna_path column present but all values are empty; dropping the column.")
            df = df.drop(columns=["rna_path"])
            has_rna_col = False
        else:
            n_with_rna = int((~rna_empty_mask).sum())
            print(f"rna_path column present; {n_with_rna}/{len(df)} sample(s) have an RNA path, the rest left empty.")
    else:
        print("No rna_path column found; proceeding without RNA.")

    # ---- Optional strand / pairedEnd columns (RNA only) ----
# ---- Optional strand / pairedEnd columns (RNA only) ----
    if has_rna_col:
        df = _ResolveRNAColumn(df, "strand")
        df = _ResolveRNAColumn(df, "pairedEnd")

    # HPO ID format: HP: + 7 digits
    hpo_pattern = re.compile(r"^HP:\d{7}$")
    for idx, row in df.iterrows():
        row_num = idx + 2
        sample_id = str(row["sampleID"]).strip()

        vcf_raw = row["vcf_path"]
        hpo_raw = row["hpo_path"]

        # ---- Check VCF path ----
        if pd.isna(vcf_raw) or str(vcf_raw).strip() == "":
            raise ValueError(f"Missing vcf_path for sample {sample_id} at row {row_num}")
        vcf_path = Path(str(vcf_raw).strip())

        if not vcf_path.exists():
            raise FileNotFoundError(f"VCF file not found for sample {sample_id}: {vcf_path}")

        # ---- Check RNA path (optional) ----
        # Placed BEFORE HPO handling on purpose: the HPO block can `continue`,
        # which would otherwise skip RNA validation.
        if has_rna_col:
            rna_raw = row["rna_path"]
            if pd.isna(rna_raw) or str(rna_raw).strip() == "":
                pass  # this sample has no RNA file; leave it empty
            else:
                rna_path = Path(str(rna_raw).strip())
                if not rna_path.exists():
                    raise FileNotFoundError(f"RNA file not found for sample {sample_id}: {rna_path}")

        # ---- Check HPO path string ----
        if pd.isna(hpo_raw) or str(hpo_raw).strip() == "":
            raise ValueError(f"Missing hpo_path for sample {sample_id} at row {row_num}")

        hpo_path = Path(str(hpo_raw).strip())

        # ---- HPO file handling ----
        if not hpo_path.exists():
            if fulfill_empty_hpo:
                print(f"HPO file not found for sample {sample_id}, creating default HPO file with HP:0000001: {hpo_path}")
                hpo_path.parent.mkdir(parents=True, exist_ok=True)
                with open(hpo_path, "w") as f:
                    f.write("HP:0000001\n")
                continue
            else:
                raise FileNotFoundError(f"HPO file not found for sample {sample_id}: {hpo_path}")

        # ---- Only validate HPO files that already exist ----
        invalid_lines = []
        valid_count = 0

        with open(hpo_path, "r") as f:
            for line_num, line in enumerate(f, start=1):
                term = line.strip()

                # Ignore blank lines
                if term == "":
                    continue

                if hpo_pattern.match(term):
                    valid_count += 1
                else:
                    invalid_lines.append((line_num, term))

        if invalid_lines:
            error_msg = "\n".join(
                [f"  line {line_num}: {term}" for line_num, term in invalid_lines]
            )

            raise ValueError(
                f"Invalid HPO format in file for sample {sample_id}: {hpo_path}\n"
                f"Expected format: HP: followed by 7 digits, e.g. HP:0000957\n"
                f"Invalid lines:\n{error_msg}"
            )

        if valid_count == 0:
            if fulfill_empty_hpo:
                print(f"HPO file is empty for sample {sample_id}, creating default HPO file with HP:0000001: {hpo_path}")
                with open(hpo_path, "w") as f:
                    f.write("HP:0000001\n")
            else:
                raise ValueError(
                    f"HPO file is empty or contains only blank lines for sample "
                    f"{sample_id}: {hpo_path}"
                )

    print('All VCF files are found.')
    print('All HPO files are found and validated.')
    if has_rna_col:
        print('rna_path column kept; provided RNA files validated, empty rows left as-is.')
        print("strand / pairedEnd resolved; 'auto' entries will be detected from the BAM.")

    return df

def LoadRNABackground(csv_path, existing_sample_ids=None):
    """
    Load and validate a supplementary RNA background samplesheet (controls).

    Background samples are added to the FRASER/OUTRIDER cohort so the outlier
    models have enough samples to fit when the user's own cohort is small.

    Required columns:
        - sampleID : filename-safe label, only needs to be unique and not clash
                     with the main samplesheet. The name itself is not meaningful
                     for background/control samples.
        - rna_path : path to an RNA file (e.g. BAM). Rows whose file does not
                     exist are dropped (not an error) - only real files are kept.

    Optional columns (same rules as the main samplesheet):
        - strand    : unstranded | forward | reverse | auto
        - pairedEnd : yes | no | auto
      Case-insensitive. Missing columns are created and filled with 'auto';
      blank or invalid values become 'auto' (invalid ones with a warning).

    Any other column is ignored.

    Note: this function does NOT check for .bai index files. Index existence is
    handled later in the pipeline (generate one if missing, reuse if present).

    Args:
        csv_path: path to the background CSV.
        existing_sample_ids: optional iterable of sampleIDs already in the main
            cohort. Background sampleIDs must not collide with them.

    Returns:
        DataFrame with columns ['sampleID', 'rna_path', 'strand', 'pairedEnd'],
        only rows whose file exists.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"RNA background samplesheet not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("RNA background samplesheet is empty.")

    # ---- Required columns ----
    required_cols = {"sampleID", "rna_path"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"RNA background samplesheet is missing required columns: {sorted(missing_cols)}"
        )
    print("All required columns are found.")

    # Keep the required columns plus the optional RNA library-layout ones
    keep_cols = ["sampleID", "rna_path"] + [
        c for c in ("strand", "pairedEnd") if c in df.columns
    ]
    ignored = [c for c in df.columns if c not in keep_cols]
    if ignored:
        print(f"Ignoring extra column(s): {ignored}")
    df = df[keep_cols].copy()

    # ---- sampleID: empty ----
    empty_sample_mask = df["sampleID"].isna() | (df["sampleID"].astype(str).str.strip() == "")
    if empty_sample_mask.any():
        bad_rows = (df.index[empty_sample_mask] + 2).tolist()
        raise ValueError(f"RNA background contains empty sampleID values at rows: {bad_rows}")
    df["sampleID"] = df["sampleID"].astype(str).str.strip()

    # ---- sampleID: filename safety (still used as a sample name) ----
    sample_id_pattern = re.compile(r"^[A-Za-z0-9._-]+$")
    invalid_sample_mask = ~df["sampleID"].str.match(sample_id_pattern)
    if invalid_sample_mask.any():
        bad_entries = [
            {"row": int(idx + 2), "sampleID": df.loc[idx, "sampleID"]}
            for idx in df.index[invalid_sample_mask]
        ]
        raise ValueError(
            "RNA background contains invalid sampleID values.\n"
            "sampleID will be used as a sample name/filename, so it may only contain:\n"
            "  letters A-Z/a-z, numbers 0-9, dot '.', underscore '_', and hyphen '-'.\n"
            f"Invalid entries: {bad_entries}"
        )
    print("All sampleID values are filename-safe.")

    # ---- sampleID: duplicates within the background ----
    duplicated = df.loc[df["sampleID"].duplicated(), "sampleID"].tolist()
    if duplicated:
        raise ValueError(f"RNA background contains duplicated sampleID values: {duplicated}")

    # ---- sampleID: collision with the main cohort (the one constraint that matters) ----
    if existing_sample_ids is not None:
        collisions = sorted(set(df["sampleID"]) & set(map(str, existing_sample_ids)))
        if collisions:
            raise ValueError(
                "RNA background sampleID(s) collide with the main cohort; sample names "
                "must be unique across the combined cohort:\n"
                f"  {collisions}"
            )
    print("No empty, duplicated, or colliding sample IDs.")

    # ---- rna_path: empty rows are dropped ----
    rna_empty_mask = df["rna_path"].isna() | (df["rna_path"].astype(str).str.strip() == "")
    if rna_empty_mask.any():
        dropped_empty = df.loc[rna_empty_mask, "sampleID"].tolist()
        print(f"Dropping {len(dropped_empty)} row(s) with empty rna_path: {dropped_empty}")
        df = df.loc[~rna_empty_mask].copy()

    df["rna_path"] = df["rna_path"].astype(str).str.strip()

    # ---- rna_path: drop rows whose file does not exist (not an error) ----
    exists_mask = df["rna_path"].apply(lambda p: Path(p).exists())
    if (~exists_mask).any():
        dropped_missing = df.loc[~exists_mask, ["sampleID", "rna_path"]]
        print(f"Dropping {int((~exists_mask).sum())} row(s) whose RNA file was not found:")
        print(dropped_missing.to_string(index=False))
        df = df.loc[exists_mask].copy()

    if df.empty:
        raise ValueError("No usable background samples remain after dropping missing files.")

    # ---- Optional strand / pairedEnd columns ----
    # Resolved after the row drops so warnings only mention rows that survive.
    df = _ResolveRNAColumn(df, "strand")
    df = _ResolveRNAColumn(df, "pairedEnd")

    print(f"{len(df)} background RNA file(s) found and kept.")
    return df[["sampleID", "rna_path", "strand", "pairedEnd"]].reset_index(drop=True)

def CheckLLMServer(ollama_url, model_name=None, timeout=5):
    """
    Confirm a server answers and, if asked, that it holds the model.

    Worth calling before a run rather than discovering it during one: the
    agents meet a wrong URL or a missing model one request at a time, hours
    in, and every failure looks like a model error rather than a setup one.

    Returns the model names the server holds.
    """
    url = str(ollama_url).rstrip("/")
    try:
        response = requests.get(f"{url}/api/tags", timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"No Ollama server answering at {url} ({type(exc).__name__}). "
            f"Start one with Setup.LaunchLocalLLMServer() on this machine, or "
            f"Setup.LaunchLLMServer() on SLURM, or pass the URL of a server "
            f"running elsewhere."
        ) from exc

    models = [m.get("name", "") for m in response.json().get("models", [])]
    if model_name and not any(m == model_name or m.startswith(f"{model_name}:")
                              for m in models):
        raise RuntimeError(
            f"{url} is running but does not hold {model_name!r}. It has: "
            f"{models or '(none)'}. Pull it with `ollama pull {model_name}` "
            f"on that machine.")

    print(f"LLM server ready: {url}"
          + (f"; model={model_name}" if model_name else "")
          + f"; {len(models)} model(s) available")
    return models

def LoadTrioSheet(csv_path, samplesheet):
    """
    Load and validate a family samplesheet: the probands' relatives.

    Relatives are read for their genotypes only. They are never analysed as
    cases, which is why they live in their own table rather than as rows of
    the main samplesheet - a row there goes through the whole pipeline, and a
    mother's VCF needs none of it.

    Required columns:
        - probandID : a sampleID in the main samplesheet. The family key.
        - relation  : father | mother | sibling
        - sampleID  : label for this relative. May also appear in the main
                      samplesheet, which is how an affected sibling that is
                      also a case of its own is expressed.
        - vcf_path  : the relative's VCF or gVCF, bgzip-compressed.

    Optional columns:
        - sex      : male | female | unknown. Implied for father and mother;
                     only siblings genuinely need it, and only to resolve
                     hemizygosity on X.
        - affected : affected | unaffected | unknown. Default unknown rather
                     than unaffected: an affected parent transmitting a
                     dominant variant is ordinary, and assuming otherwise
                     turns the best segregation evidence into a contradiction.

    Args:
        csv_path:    path to the family samplesheet.
        samplesheet: the loaded main samplesheet, used to check every
                     probandID resolves.

    Returns:
        A validated DataFrame, one row per relative.
    """
    RELATIONS = {"father", "mother", "sibling"}
    SEXES = {"male", "female", "unknown"}
    AFFECTED = {"affected", "unaffected", "unknown"}
    IMPLIED_SEX = {"father": "male", "mother": "female"}

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Trio sheet not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Trio sheet is empty.")

    required = {"probandID", "relation", "sampleID", "vcf_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Trio sheet is missing required columns: {sorted(missing)}")

    def rows_of(mask):
        """Spreadsheet row numbers, for an error a user can act on."""
        return (df.index[mask] + 2).tolist()

    for col in ("probandID", "relation", "sampleID", "vcf_path"):
        blank = df[col].isna() | (df[col].astype(str).str.strip() == "")
        if blank.any():
            raise ValueError(f"Trio sheet has empty {col} at rows: {rows_of(blank)}")
        df[col] = df[col].astype(str).str.strip()

    df["relation"] = df["relation"].str.lower()
    bad = ~df["relation"].isin(RELATIONS)
    if bad.any():
        raise ValueError(
            f"Trio sheet has unknown relation values at rows {rows_of(bad)}: "
            f"{sorted(set(df.loc[bad, 'relation']))}. Use one of {sorted(RELATIONS)}.")

    # A probandID that resolves to nothing annotates nothing, and would do so
    # without a word. One typo would cost a whole family, so it is an error.
    known = set(samplesheet["sampleID"].astype(str))
    unknown_proband = ~df["probandID"].isin(known)
    if unknown_proband.any():
        raise ValueError(
            f"Trio sheet rows {rows_of(unknown_proband)} name probandIDs that "
            f"are not in the main samplesheet: "
            f"{sorted(set(df.loc[unknown_proband, 'probandID']))}")

    dup = df["sampleID"].duplicated(keep=False)
    if dup.any():
        raise ValueError(
            f"Trio sheet has duplicate sampleIDs at rows {rows_of(dup)}: "
            f"{sorted(set(df.loc[dup, 'sampleID']))}. "
            f"One row per relative; a relative of two probands needs two "
            f"distinct sampleIDs.")

    for rel in ("father", "mother"):
        counts = df[df["relation"] == rel].groupby("probandID").size()
        many = counts[counts > 1]
        if len(many):
            raise ValueError(
                f"These probands have more than one {rel}: {list(many.index)}")

    missing_vcf = ~df["vcf_path"].map(lambda p: Path(p).exists())
    if missing_vcf.any():
        raise ValueError(
            f"Trio sheet rows {rows_of(missing_vcf)} point at VCF files that "
            f"do not exist: {df.loc[missing_vcf, 'vcf_path'].tolist()}")

    # A missing index only costs speed - the scan falls back to reading the
    # whole file - so it is a warning, not an error.
    no_index = ~df["vcf_path"].map(
        lambda p: Path(str(p) + ".tbi").exists() or Path(str(p) + ".csi").exists())
    if no_index.any():
        print(f"  WARNING: no .tbi/.csi index beside {int(no_index.sum())} VCF(s); "
              f"those will be scanned linearly, which is slow for a gVCF:")
        for p in df.loc[no_index, "vcf_path"]:
            print(f"    {p}")

    # sex: implied for parents, and a contradiction there usually means the
    # whole row was filled in against the wrong relative.
    if "sex" not in df.columns:
        df["sex"] = "unknown"
    df["sex"] = df["sex"].fillna("unknown").astype(str).str.strip().str.lower()
    df.loc[df["sex"] == "", "sex"] = "unknown"
    bad_sex = ~df["sex"].isin(SEXES)
    if bad_sex.any():
        raise ValueError(
            f"Trio sheet has unknown sex values at rows {rows_of(bad_sex)}: "
            f"{sorted(set(df.loc[bad_sex, 'sex']))}. Use one of {sorted(SEXES)}.")
    for rel, implied in IMPLIED_SEX.items():
        wrong = (df["relation"] == rel) & (df["sex"] != implied) & (df["sex"] != "unknown")
        if wrong.any():
            print(f"  WARNING: rows {rows_of(wrong)} are '{rel}' but sex is not "
                  f"'{implied}'; check the row is not describing someone else")
        df.loc[df["relation"] == rel, "sex"] = implied

    if "affected" not in df.columns:
        df["affected"] = "unknown"
    df["affected"] = df["affected"].fillna("unknown").astype(str).str.strip().str.lower()
    df.loc[df["affected"] == "", "affected"] = "unknown"
    bad_aff = ~df["affected"].isin(AFFECTED)
    if bad_aff.any():
        raise ValueError(
            f"Trio sheet has unknown affected values at rows {rows_of(bad_aff)}: "
            f"{sorted(set(df.loc[bad_aff, 'affected']))}. "
            f"Use one of {sorted(AFFECTED)}.")

    df = df[["probandID", "relation", "sampleID", "vcf_path", "sex", "affected"]]

    print(f"Trio sheet: {len(df)} relative(s) for "
          f"{df['probandID'].nunique()} of {len(known)} proband(s)")
    for pid, sub in df.groupby("probandID"):
        have = ", ".join(sorted(sub["relation"]))
        print(f"  {pid}: {have}")
    silent = sorted(known - set(df["probandID"]))
    if silent:
        print(f"  no relatives supplied for {len(silent)} proband(s): "
              f"{', '.join(silent)}")

    return df



OLLAMA_CONTAINER = "docker://ollama/ollama:0.18.0"

_LOGIN_ENV_CACHE = {}


def _login_env(*modules):
    """
    What a login shell adds to this environment, after loading `modules`.

    A notebook kernel inherits whatever started it, which on a cluster is
    routinely shorter than what the user sees in a terminal: PATH entries,
    SLURM_CONF and LD_LIBRARY_PATH all arrive through /etc/profile.d or a
    module, and neither runs for a non-login shell.

    Resolving a binary is not enough by itself. SLURM's client needs
    SLURM_CONF to know which controller to ask; without it sbatch runs, finds
    no configuration, falls back to a DNS SRV lookup and dies on "Unknown
    host" - a message naming nothing the user could act on.

    Only the variables that differ come back, so a caller merges what the
    login shell adds instead of replacing what the kernel already has. PATH
    and LD_LIBRARY_PATH are appended rather than substituted: the kernel's own
    entries, the active conda environment above all, have to keep winning.

    Empty when the probe fails, which leaves every caller where it was.
    """
    key = tuple(modules)
    if key in _LOGIN_ENV_CACHE:
        return _LOGIN_ENV_CACHE[key]

    loads = "".join(f"module load {m} 2>/dev/null; " for m in modules)
    try:
        # env -0, not env: a value may legitimately contain a newline.
        probe = subprocess.run(["bash", "-lc", f"{loads}env -0"],
                               text=True, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        probe = None

    changed = {}
    if probe is not None and probe.returncode == 0:
        for entry in probe.stdout.split("\0"):
            name, sep, value = entry.partition("=")
            if sep and os.environ.get(name) != value:
                changed[name] = value
        for name in ("PATH", "LD_LIBRARY_PATH"):
            if name in changed and os.environ.get(name):
                changed[name] = os.environ[name] + ":" + changed[name]

    _LOGIN_ENV_CACHE[key] = changed
    return changed


def _container_exec(container_exec=None):
    """
    The singularity or apptainer binary used to run OLLAMA_CONTAINER.

    Falls back to a login shell when the kernel cannot see one, since
    `module load singularity` is a shell function the kernel never ran.
    """
    if container_exec:
        return container_exec
    search = _login_env("singularity").get("PATH", os.environ.get("PATH", ""))
    for name in ("singularity", "apptainer"):
        found = shutil.which(name, path=search)
        if found:
            return found
    raise RuntimeError(
        "No singularity or apptainer, in this environment or in a login "
        "shell. Pass container_exec='/path/to/singularity'; "
        "`which singularity` in a terminal gives the path.")


def LaunchLLMServer(
    partition="", nodelist=None, port=12321, num_parallel=2,
    model_name="gpt-oss:20b", job_name="ollama_server", log_dir="",
    timeout_seconds=300, mem="64G", cpus_per_task=4, gpus=1,
):
    """
    Launch an Ollama LLM server via SLURM + Singularity, wait until ready,
    and return its connection information.

    Parameters
    ----------
    mem:
        SLURM system-memory request, for example "64G".
        This is CPU RAM, not GPU VRAM.
    cpus_per_task:
        Number of CPU cores allocated to the Ollama server.
    gpus:
        Number of GPUs requested from SLURM.

    Returns
    -------
    dict
        model_name, ollama_url, num_parallel, job_id, and node.
    """

    # SLURM's client and Singularity both arrive through the module system on
    # a typical cluster, and a notebook kernel has run neither. Resolved once
    # here: the environment goes to every SLURM call below, and the binary
    # goes into the script, which cannot load a module itself.
    slurm_env = {**os.environ, **_login_env("slurm", "singularity")}
    search = slurm_env.get("PATH", "")

    if shutil.which("sbatch", path=search) is None:
        raise RuntimeError(
            f"No sbatch in this environment or in a login shell, so this host "
            f"({os.uname().nodename}) cannot submit SLURM jobs. Run from a "
            f"submit host, or serve on this machine with "
            f"Setup.LaunchLocalLLMServer(container=Setup.OLLAMA_CONTAINER).")

    singularity_bin = shutil.which("singularity", path=search)
    if singularity_bin is None:
        raise RuntimeError(
            f"No singularity in this environment or in a login shell; the "
            f"batch script needs it to run {OLLAMA_CONTAINER}.")

    nodelist_line = f"#SBATCH --nodelist={nodelist}" if nodelist else ""

    log_path = Path(log_dir) / f"{job_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
{nodelist_line}
#SBATCH --output={log_path}
#SBATCH --mem={mem}
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --gres=gpu:{gpus}

set -euo pipefail

# Absolute path, not `module load`: a batch script runs under a non-login,
# non-interactive bash, which never sources the profile that defines `module`.
# The submitting process resolved this binary while it still had a shell to
# ask.
{singularity_bin} exec --nv \\
    --env OLLAMA_HOST=0.0.0.0:{port} \\
    --env OLLAMA_NUM_PARALLEL={num_parallel} \\
    {OLLAMA_CONTAINER} \\
    bash -c '
        ollama serve &
        server_pid=$!

        sleep 10
        ollama pull "{model_name}"

        wait "$server_pid"
    '
"""

    # Generate temporary SLURM script
    with tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False) as f:
        f.write(script)
        script_path = f.name

    # Submit job
    try:
        result = subprocess.run(["sbatch", "--parsable", script_path],
                                check=True, text=True, capture_output=True, env=slurm_env)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"sbatch failed:\n{exc.stderr}") from exc

    job_id = result.stdout.strip().split(";")[0]
    print(f"Submitted SLURM job id: {job_id}, mem={mem}, gpus={gpus}, "
          f"waiting for it to start ...")

    # Wait for job to enter RUNNING state
    start = time.time()
    node = None

    while time.time() - start < timeout_seconds:
        q = subprocess.run(["squeue", "-j", job_id, "-h", "-o", "%T|%N|%R"],
                           check=True, text=True, capture_output=True, env=slurm_env)
        output = q.stdout.strip()
        elapsed = int(time.time() - start)

        if output:
            state, node_field, reason = output.split("|", 2)
            if state == "RUNNING":
                node = node_field
                print(f"Job RUNNING on node: {node}")
                break
            if state in {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                         "OUT_OF_MEMORY"}:
                raise RuntimeError(f"SLURM job {job_id} entered state={state}; "
                                   f"reason={reason}. Log: {log_path}")
            print(f"  [{elapsed}s] state={state}, reason={reason}, waiting ...",
                  flush=True)
        else:
            # Job may already have exited and disappeared from squeue.
            status = subprocess.run(
                ["sacct", "-j", job_id, "--noheader", "--parsable2",
                 "--format=State,ExitCode"],
                check=False, text=True, capture_output=True, env=slurm_env)
            status_text = status.stdout.strip()
            if status_text:
                raise RuntimeError(f"Job {job_id} left squeue before becoming "
                                   f"ready. Status:\n{status_text}\n"
                                   f"Log: {log_path}")
            print(f"  [{elapsed}s] job not currently visible in squeue",
                  flush=True)

        time.sleep(3)
    else:
        subprocess.run(["scancel", job_id], check=False, env=slurm_env)
        raise TimeoutError(f"Job {job_id} did not start within "
                           f"{timeout_seconds} seconds and was cancelled. "
                           f"Check SLURM reason and log: {log_path}")

    # Wait for Ollama API and requested model
    ollama_url = f"http://{node}:{port}"
    print(f"Waiting for Ollama API at {ollama_url} ...")

    while time.time() - start < timeout_seconds:
        try:
            response = requests.get(f"{ollama_url}/api/tags", timeout=2)
            if response.status_code == 200:
                models = [m.get("name", "") for m in response.json().get("models", [])]
                if model_name in models or any(model_name in n for n in models):
                    print(f"LLM server ready: {ollama_url}; model={model_name}")
                    return {"model_name": model_name, "ollama_url": ollama_url,
                            "num_parallel": num_parallel, "job_id": job_id,
                            "node": node, "mem": mem, "gpus": gpus}
                print(f"Ollama is running, but {model_name} is not loaded yet. "
                      f"Available models: {models}", flush=True)
        except requests.exceptions.RequestException:
            pass

        time.sleep(5)

    subprocess.run(["scancel", job_id], check=False, env=slurm_env)
    raise TimeoutError(f"Ollama did not become ready within {timeout_seconds} "
                       f"seconds. Job {job_id} was cancelled. Log: {log_path}")

def LaunchLocalLLMServer(model_name="gpt-oss:20b", port=12321, num_parallel=2,
                         log_dir="", timeout_seconds=600, host="127.0.0.1",
                         container=None, container_exec=None):
    """
    Start an Ollama server on this machine and wait until it holds the model.

    For a workstation or a single GPU box, anywhere there is no SLURM. The
    return value has the same shape as LaunchLLMServer's, so nothing
    downstream changes.

    A server already listening on `port` is adopted rather than replaced: a
    second `ollama serve` would fail on the bound address, and a server someone
    else started is not this function's to take over.

    OLLAMA_NUM_PARALLEL is read once at startup, so it applies only to a server
    this call starts; an adopted one keeps whatever it was given. If the agents
    run far slower than num_parallel suggests, that is the first thing to check.

    Args:
        model_name: Ollama model identifier, pulled if the server lacks it.
        port: port to serve on. 11434 is Ollama's own default.
        num_parallel: requests served at once. Match the agents' num_parallel.
            More than the GPU's memory allows makes Ollama queue rather than
            fail, which presents as slowness with nothing in the log.
        log_dir: where ollama-server.log goes. The working directory if empty.
        timeout_seconds: covers startup and the model pull together; a first
            pull of a 20B model is several minutes on a fast link.
        host: 127.0.0.1 keeps the server off the network. Use 0.0.0.0 only to
            reach it from another machine, and only on a trusted one - Ollama
            has no authentication.
        container: run Ollama out of this image instead of a binary on PATH -
            pass Setup.OLLAMA_CONTAINER for the one SLURM uses. This is the
            usual case on a cluster: the node has singularity but no ollama,
            and nothing can be installed into it. None uses the host's own
            ollama, which suits a workstation.
        container_exec: path to singularity or apptainer. Found on PATH when
            not given, which fails if the kernel started before
            `module load singularity`.

    Returns:
        dict with model_name, ollama_url, num_parallel, pid and node, plus
        reused=True when an existing server was adopted.
    """
    url = f"http://{host}:{port}"
    log_path = Path(log_dir or ".") / "ollama-server.log"
    pull_env = {**os.environ, "OLLAMA_HOST": f"{host}:{port}"}

    # How ollama gets invoked, settled once so `serve` and `pull` cannot end
    # up disagreeing about which ollama they mean.
    if container:
        exe = _container_exec(container_exec)
        # --nv only where there is a driver to bind: it fails outright on a
        # CPU-only host, and the message says nothing about GPUs.
        nv = ["--nv"] if shutil.which("nvidia-smi") else []
        serve_cmd = [exe, "exec", *nv,
                     "--env", f"OLLAMA_HOST={host}:{port}",
                     "--env", f"OLLAMA_NUM_PARALLEL={num_parallel}",
                     container, "ollama", "serve"]
        # The client only has to reach the server, which shares the host's
        # network namespace, so this one needs neither a GPU nor a parallelism
        # setting - the server already has both.
        pull_cmd = [exe, "exec", "--env", f"OLLAMA_HOST={host}:{port}",
                    container, "ollama", "pull", model_name]
    else:
        serve_cmd = ["ollama", "serve"]
        pull_cmd = ["ollama", "pull", model_name]

    try:
        requests.get(f"{url}/api/tags", timeout=2).raise_for_status()
        print(f"Ollama already listening at {url}; reusing it")
        pid, reused = None, True
    except requests.exceptions.RequestException:
        if not container and shutil.which("ollama") is None:
            raise RuntimeError(
                f"ollama is not on PATH and nothing answers at {url}. Install "
                f"it with `curl -fsSL https://ollama.com/install.sh | sh`, "
                f"serve it from the image instead with "
                f"container=Setup.OLLAMA_CONTAINER, or pass ollama_url to "
                f"Setup.LLMConfig if a server runs somewhere else.")

        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**pull_env, "OLLAMA_NUM_PARALLEL": str(num_parallel)}
        # start_new_session so the server outlives the notebook kernel: a
        # restart should not take a loaded 20B model down with it.
        with open(log_path, "ab") as handle:
            proc = subprocess.Popen(serve_cmd, env=env,
                                    stdout=handle, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        pid, reused = proc.pid, False
        print(f"Started ollama serve (pid {pid}); log: {log_path}", flush=True)

        start = time.time()
        while time.time() - start < timeout_seconds:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"ollama serve exited with code {proc.returncode}. "
                    f"Log: {log_path}")
            try:
                requests.get(f"{url}/api/tags", timeout=2).raise_for_status()
                break
            except requests.exceptions.RequestException:
                time.sleep(2)
        else:
            raise TimeoutError(
                f"Ollama did not answer at {url} within {timeout_seconds}s. "
                f"Log: {log_path}")

    held = [m.get("name", "") for m in
            requests.get(f"{url}/api/tags", timeout=10).json().get("models", [])]
    if not any(m == model_name or m.startswith(f"{model_name}:") for m in held):
        # Streamed to the notebook rather than captured: a multi-gigabyte
        # download with no output is indistinguishable from a hang.
        print(f"Pulling {model_name} ...", flush=True)
        if subprocess.run(pull_cmd, env=pull_env).returncode:
            raise RuntimeError(
                f"`ollama pull {model_name}` failed. Check the name against "
                f"`ollama list` or the model library.")

    CheckLLMServer(url, model_name)
    return {"model_name": model_name, "ollama_url": url,
            "num_parallel": num_parallel, "pid": pid, "node": host,
            "reused": reused}

def StopLLMServer(server):
    """
    Stop a server started by LaunchLLMServer or LaunchLocalLLMServer.

    Takes the dict either of them returned. A bare SLURM job id still works,
    for notebooks written against the earlier signature. A server that was
    already running when RareCollab found it is left alone - adopting one does
    not make it ours to kill.
    """
    # Cached after the first call, so asking again here is free.
    slurm_env = {**os.environ, **_login_env("slurm")}

    if not isinstance(server, dict):
        subprocess.run(["scancel", str(server)], check=True, env=slurm_env)
        print(f"Cancelled SLURM job {server}")
        return

    if server.get("job_id"):
        subprocess.run(["scancel", str(server["job_id"])], check=True,
                       env=slurm_env)
        print(f"Cancelled SLURM job {server['job_id']}")
        return

    pid = server.get("pid")
    if pid is None:
        print("This server was already running when RareCollab found it; "
              "leaving it alone.")
        return

    # The process group, not the process: start_new_session made it a leader,
    # and ollama's model runners are its children.
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except ProcessLookupError:
        print(f"Process {pid} is already gone")
        return

    for _ in range(20):
        time.sleep(0.5)
        try:
            os.killpg(os.getpgid(pid), 0)
        except ProcessLookupError:
            print(f"Stopped ollama (pid {pid})")
            return
    os.killpg(os.getpgid(pid), signal.SIGKILL)
    print(f"Stopped ollama (pid {pid}, needed SIGKILL)")

def LLMConfig(model_name="gpt-oss:20b",
              ollama_url="http://127.0.0.1:12321",
              num_parallel=1,
              temperature=0.7,
              ):
    """
    Build a single-LLM config dict for one or all agents.
    
    Args:
        model_name: Ollama model identifier (e.g., 'gpt-oss:20b').
        ollama_url: Ollama server endpoint, including scheme and port.
        temperature: LLM sampling temperature.
    
    Returns:
        dict with keys 'model_name', 'ollama_url', 'temperature'.
    """
    return {
        "model_name": model_name,
        "ollama_url": ollama_url,
        "temperature": temperature,
        "num_parallel": num_parallel,
    }