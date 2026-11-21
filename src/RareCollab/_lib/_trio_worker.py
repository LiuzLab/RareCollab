"""
Read a relative's genotype at each of a proband's candidate variants.

This module answers one question per variant per relative - what did this
person have here, and how confident can we be - and nothing about what that
means. The interpretation lives separately, because the two have different
failure modes: a genotype read wrong is a bug, while a genotype read right
and interpreted against the wrong inheritance model is a judgement call.
"""

import bisect
import pysam
import pandas as pd

# Symbolic ALT alleles that mark a gVCF reference block.
GVCF_REF_ALTS = {"<NON_REF>", "<*>", "."}

# Window (bp) for reporting an unmatched parental indel near a candidate
# indel, which usually means the two callers wrote the same indel differently.
INDEL_WINDOW = 25

# Pseudoautosomal regions on X, 1-based inclusive.
PAR = {
    "hg19": [(60001, 2699520), (154931044, 155260560)],
    "hg38": [(10001, 2781479), (155701383, 156030895)],
}

# A couple of chromosomes are enough to tell the builds apart, and their
# lengths are in every VCF header. Checked because the failure it catches is
# silent and total: parent coordinates off by a few million bases make every
# variant look de novo, with nothing in the output to suggest otherwise.
CONTIG_LENGTHS = {
    "hg19": {"1": 249250621, "2": 243199373, "17": 81195210},
    "hg38": {"1": 248956422, "2": 242193529, "17": 83257441},
}


def assert_build(header_lines, ref_ver, vcf_path):
    """Raise if this VCF was called against a different genome build."""
    expect = CONTIG_LENGTHS.get(ref_ver)
    if expect is None:
        return
    for line in header_lines:
        if not line.startswith("##contig="):
            continue
        body = line[len("##contig=<"):].rstrip(">")
        parts = dict(p.split("=", 1) for p in body.split(",") if "=" in p)
        name = parts.get("ID", "")
        bare = name[3:] if name.lower().startswith("chr") else name
        want = expect.get(bare)
        if want is None:
            continue
        got = to_int(parts.get("length"))
        if got is not None and got != want:
            raise ValueError(
                f"{vcf_path} looks like a different genome build: contig "
                f"{name} is {got:,} bp, but {ref_ver} has {want:,}. "
                f"Trio analysis needs every VCF on the build given by "
                f"ref_ver.")
        return

# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------
def contig_map(contigs):
    """
    varId chromosome -> the name this file uses, built from the file itself.

    Three conventions collide here. VCFs spell chromosomes either bare or with
    a chr prefix; the mitochondrion is MT or M; and a RareCollab varId writes
    X as 23 and Y as 24, which no VCF does. Guessing any of these wrong
    produces an empty query rather than an error, which reads downstream as
    "the relative does not carry it" - the most expensive wrong answer this
    module can give.
    """
    available = set(contigs)
    wanted = {str(i): [str(i)] for i in range(1, 23)}
    wanted["23"] = ["X"]
    wanted["24"] = ["Y"]
    wanted["MT"] = ["MT", "M"]

    out = {}
    for key, aliases in wanted.items():
        for alias in aliases:
            for candidate in (alias, f"chr{alias}"):
                if candidate in available:
                    out[key] = candidate
                    break
            if key in out:
                break
    return out


def trim_alleles(pos, ref, alt):
    """Minimal representation: trim the shared suffix, then the shared prefix."""
    ref, alt = ref.upper(), alt.upper()
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt = ref[1:], alt[1:]
        pos += 1
    return pos, ref, alt


def parse_var_id(var_id):
    """'13_20763620_A_G' -> ('13', 20763620, 'A', 'G'), minimal representation."""
    chrom, pos, ref, alt = str(var_id).split("_", 3)
    pos, ref, alt = trim_alleles(int(pos), ref, alt)
    return str(chrom), pos, ref, alt


def in_par(var_chrom, pos, build):
    """True inside a pseudoautosomal region, where X is not hemizygous in males."""
    return var_chrom == "23" and any(s <= pos <= e for s, e in PAR[build])


# ---------------------------------------------------------------------------
# Genotype
# ---------------------------------------------------------------------------
def sample_fields(fmt, sample):
    keys = fmt.split(":")
    vals = sample.split(":")
    return dict(zip(keys, vals + ["."] * (len(keys) - len(vals))))


def to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def recode_gt(gt, alt_index):
    """
    Rewrite a GT relative to one ALT: 0 = ref, 1 = this ALT, x = another ALT.

    alt_index None means no ALT of this record is the one being asked about,
    so every non-reference allele becomes x.
    """
    sep = "|" if "|" in gt else "/"
    out = []
    for a in gt.replace("|", "/").split("/"):
        if a == ".":
            out.append(".")
        elif a == "0":
            out.append("0")
        elif alt_index is not None and a == str(alt_index):
            out.append("1")
        else:
            out.append("x")
    return sep.join(out)


def gt_state(recoded):
    """ref / het / hom / hemi / other / nc from a recoded GT."""
    if not recoded:
        return "nc"
    alleles = recoded.replace("|", "/").split("/")
    n_alt = alleles.count("1")
    if n_alt == 0:
        if "." in alleles:
            return "nc"
        return "other" if "x" in alleles else "ref"
    if len(alleles) == 1:
        return "hemi"
    return "hom" if n_alt == len(alleles) else "het"


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------
# How much a record is worth when several cover the same site. A record that
# names the variant beats one that merely covers the position, which beats a
# reference block, which beats nothing.
_SOURCE_RANK = {"uncovered": 0, "refblock": 1, "overlap": 2, "match": 3}


def _best(prev, new):
    return new if prev is None or _SOURCE_RANK[new["source"]] > _SOURCE_RANK[prev["source"]] else prev


def scan_relative(vcf_path, var_ids, ref_ver=None, min_dp=10, sample_name=None):
    """
    Resolve every candidate variant in one relative's VCF or gVCF.

    One indexed query per variant rather than one pass over the file: a WGS
    gVCF is tens of gigabytes and a proband has a few hundred candidates, so
    the scan goes from minutes to under a second.

    Args:
        vcf_path:    bgzip-compressed VCF or gVCF with a .tbi or .csi index.
        var_ids:     candidate varIds, chrom_pos_ref_alt with X as 23, Y as 24.
        min_dp:      depth below which a reference call stops counting as
                     evidence of non-carriage. gVCF callers emit reference
                     blocks over uncovered regions too - the first block of
                     chr1 in a DeepVariant gVCF reads 0/0 with MIN_DP 0 - and
                     taking those at face value manufactures de novo calls
                     exactly where the data is thinnest.
        sample_name: which sample column to read, for a multi-sample file.

    Returns:
        {var_id: {"GT", "state", "DP", "AD", "filter", "source", "nearby_indel"}}
        source is one of match, overlap, refblock, uncovered, no_contig.
    """
    tbx = pysam.TabixFile(str(vcf_path))
    cmap = contig_map(tbx.contigs)

    # Materialised once: tbx.header is consumed by iteration, so reading it a
    # second time yields nothing.
    header = list(tbx.header)
    assert_build(header, ref_ver, vcf_path)

    chrom_line = next((h for h in header if h.startswith("#CHROM")), None)
    if chrom_line is None:
        raise ValueError(f"no #CHROM header line in {vcf_path}")
    samples = chrom_line.rstrip("\n").split("\t")[9:]
    if not samples:
        raise ValueError(f"no sample column in {vcf_path}")
    if sample_name:
        if sample_name not in samples:
            raise ValueError(f"sample {sample_name} not in {vcf_path}: {samples}")
        col = 9 + samples.index(sample_name)
    else:
        if len(samples) > 1:
            print(f"  WARNING: {vcf_path} holds {len(samples)} samples; "
                  f"reading {samples[0]}")
        col = 9

    out = {}
    for var_id in var_ids:
        v_chrom, v_pos, v_ref, v_alt = parse_var_id(var_id)
        contig = cmap.get(v_chrom)
        if contig is None:
            # Not a silent miss: an unmapped chromosome would otherwise read
            # as "this relative does not carry it" for every variant on it.
            out[var_id] = {"GT": "", "state": "nc", "DP": None, "AD": "",
                           "filter": "", "source": "no_contig",
                           "nearby_indel": False}
            continue

        v_end = v_pos + len(v_ref) - 1
        start = max(0, v_pos - 1 - INDEL_WINDOW)
        end = v_end + INDEL_WINDOW

        best = None
        overlapping_indel = False

        for line in tbx.fetch(contig, start, end):
            f = line.rstrip("\n").split("\t")
            r_pos = int(f[1])
            r_ref = f[3]
            alts = f[4].split(",")
            r_filter = f[6]
            d = sample_fields(f[8], f[col])

            if all(a in GVCF_REF_ALTS for a in alts):
                block_end = r_pos
                for kv in f[7].split(";"):
                    if kv.startswith("END="):
                        block_end = int(kv[4:])
                        break
                if not (r_pos <= v_pos <= block_end):
                    continue
                dp = to_int(d.get("MIN_DP"))
                if dp is None:
                    dp = to_int(d.get("DP"))
                covered = dp is not None and dp >= min_dp
                best = _best(best, {
                    "GT": recode_gt(d.get("GT", "./."), None),
                    "DP": dp, "AD": "", "filter": r_filter,
                    "source": "refblock" if covered else "uncovered"})
                continue

            # A gVCF variant record carries the symbolic allele alongside the
            # real ones, so index into the original ALT list: AD is aligned to
            # it, with the reference first.
            trimmed = {}
            for k, a in enumerate(alts, start=1):
                if a.startswith("<") or a in (".", "*"):
                    continue
                trimmed[k] = trim_alleles(r_pos, r_ref, a)

            match_k = next((k for k, t in trimmed.items()
                            if t == (v_pos, v_ref, v_alt)), None)
            dp = to_int(d.get("DP"))
            ad = ([to_int(x) for x in d["AD"].split(",")]
                  if d.get("AD", ".") not in (".", "") else None)

            if match_k is not None:
                ad_str = ""
                if ad and len(ad) > match_k and ad[0] is not None and ad[match_k] is not None:
                    ad_str = f"{ad[0]},{ad[match_k]}"
                best = _best(best, {
                    "GT": recode_gt(d.get("GT", "./."), match_k),
                    "DP": dp, "AD": ad_str, "filter": r_filter, "source": "match"})
                continue

            if r_pos <= v_pos <= r_pos + len(r_ref) - 1:
                # Covers the site without naming this allele - a record that
                # was called here and came out without the proband's allele.
                # Depth gates it exactly as it gates a reference block: the
                # evidence is the same claim, and min_dp exists so that a
                # thin one does not read as proof of non-carriage.
                covered = dp is not None and dp >= min_dp
                best = _best(best, {
                    "GT": recode_gt(d.get("GT", "./."), None),
                    "DP": dp, "AD": "", "filter": r_filter,
                    "source": "overlap" if covered else "uncovered"})


            r_end = r_pos + len(r_ref) - 1
            if (r_pos <= v_end and v_pos <= r_end
                    and any(len(r) != len(a) for _, r, a in trimmed.values())):
                overlapping_indel = True

        if best is None:
            best = {"GT": "", "DP": None, "AD": "", "filter": "",
                    "source": "uncovered"}

        best["state"] = gt_state(best["GT"]) if best["source"] != "uncovered" else "nc"
        # Only meaningful when the relative did not simply carry the variant.
        best["indel_overlap"] = overlapping_indel and best["source"] != "match"
        out[var_id] = best

    tbx.close()
    return out

# ---------------------------------------------------------------------------
# Interpretation
# ---------------------------------------------------------------------------
CARRY = frozenset({"het", "hom", "hemi"})
CALLED_NON_CARRIER = frozenset({"ref", "other"})

# Two de novo variants this close are almost never two events: at ~70 de novo
# per genome over 3 Gb, the chance any pair lands within 100 bp is about one
# in twelve thousand people. Clustered de novo mutations are real but rare,
# while a representation difference between two callers is common, so the
# note says what was seen and leaves the call to the reader.
CLUSTER_BP = 50


def inheritance_context(var_chrom, pos, proband_sex, ref_ver):
    """
    Which parents can possibly have transmitted a variant here.

    Outside the pseudoautosomal regions a son's X comes only from his mother
    and his Y only from his father, so the other parent's genotype is not
    weak evidence - it is no evidence, and reading "father does not carry"
    as a step towards de novo would be wrong rather than merely uncertain.
    """
    if var_chrom == "24":                      # Y
        if proband_sex == "female":
            return "y_female"
        return "y_male" if proband_sex == "male" else "unknown_sex"
    if var_chrom == "23" and not in_par(var_chrom, pos, ref_ver):
        if proband_sex == "male":
            return "x_male"
        if proband_sex == "female":
            return "autosomal"                 # daughters are diploid on X
        return "unknown_sex"
    return "autosomal"


def origin_label(zyg, context, m_state, f_state):
    """
    Observed transmission. Says nothing about whether it fits the disease.

    zyg: 1 het, 2 hom, 0 uncalled, as RareCollab writes it.
    """
    if context == "y_female":
        return "not_applicable"
    if context == "unknown_sex":
        return "unresolved"

    if context in ("x_male", "y_male"):
        # One parent is the only possible source; the other is irrelevant.
        state = m_state if context == "x_male" else f_state
        rel = "maternal" if context == "x_male" else "paternal"
        if state in CARRY:
            return rel
        if state in CALLED_NON_CARRIER:
            return "de_novo"
        return "unresolved"

    if zyg not in (1, 2):
        return "proband_uncalled"

    mc, fc = m_state in CARRY, f_state in CARRY
    m_non, f_non = m_state in CALLED_NON_CARRIER, f_state in CALLED_NON_CARRIER
    prefix = "" if zyg == 1 else "hom_"

    if mc and fc:
        return "both_parents_carry"
    if zyg == 2 and (m_non or f_non):
        return "hom_one_parent_not_carrier"
    if mc:
        return f"{prefix}maternal" if f_non else f"{prefix}maternal_father_unknown"
    if fc:
        return f"{prefix}paternal" if m_non else f"{prefix}paternal_mother_unknown"
    if m_non and f_non:
        return f"{prefix}de_novo"

    if m_non or f_non:
        # Not an absence of information: the variant is either de novo or
        # from the parent who was not tested. Which is exactly what testing
        # that parent would settle.
        return "de_novo_or_paternal" if m_non else "de_novo_or_maternal"

    return "unresolved"


def _evidence_notes(role, rec, provided, min_dp):
    """What weakens this relative's genotype, in the reader's terms."""
    if not provided:
        return [f"{role}_not_provided"]
    notes = []
    src = rec["source"]
    if src == "no_contig":
        notes.append(f"{role}_chromosome_absent_from_vcf")
    elif src == "uncovered":
        notes.append(f"{role}_uncovered")
    else:
        if src == "refblock":
            notes.append(f"{role}_ref_block")
        if src == "overlap" and rec["state"] == "other":
            notes.append(f"{role}_other_allele")
        if rec["DP"] is not None and rec["DP"] < min_dp:
            notes.append(f"{role}_lowDP")
        if src in ("match", "overlap") and rec["filter"] not in ("PASS", ".", ""):
            notes.append(f"{role}_not_pass")
    if rec.get("indel_overlap"):
        notes.append(f"{role}_indel_spans_site")
    return notes

def annotate_proband(var_ids, zyg_by_var, proband_sex, relatives,
                     ref_ver, min_dp=10):
    """
    Annotate one proband's candidates with what their relatives carried.

    Emits observations only. Whether an observation fits the gene's
    inheritance model is decided later, in Integration, because that needs
    the gene's OMIM annotation and the compound-heterozygous groups, neither
    of which exists yet at this point. Keeping the two apart also keeps them
    legible: a genotype read from a VCF is a fact, while a fit against an
    inheritance model is a judgement that can be wrong for reasons that have
    nothing to do with the sequencing.

    Args:
        var_ids:      the proband's candidate varIds, distinct.
        zyg_by_var:   {varId: zyg}, 1 het, 2 hom, 0 uncalled.
        proband_sex:  male | female | unknown.
        relatives:    the trio-sheet rows for this proband.
        ref_ver:      hg19 or hg38, for the PAR boundaries and the build check.

    Returns:
        A DataFrame, one row per varId.
    """
    scans, meta = {}, {}
    for r in relatives.itertuples(index=False):
        scans[r.sampleID] = scan_relative(
            r.vcf_path, var_ids, ref_ver=ref_ver, min_dp=min_dp)
        meta[r.sampleID] = {"relation": r.relation, "affected": r.affected,
                            "sex": r.sex}

    parent_of = {}
    for sid, m in meta.items():
        if m["relation"] in ("mother", "father"):
            parent_of[m["relation"]] = sid
    sibling_ids = [s for s, m in meta.items() if m["relation"] == "sibling"]

    blank = {"GT": "", "state": "nc", "DP": None, "AD": "", "filter": "",
             "source": "uncovered", "indel_overlap": False}

    rows, origins, coords = [], {}, {}
    for v in var_ids:
        v_chrom, v_pos, v_ref, v_alt = parse_var_id(v)
        coords[v] = (v_chrom, v_pos)
        context = inheritance_context(v_chrom, v_pos, proband_sex, ref_ver)

        got = {}
        notes = []
        for role in ("mother", "father"):
            sid = parent_of.get(role)
            rec = scans[sid][v] if sid else dict(blank)
            got[role] = rec
            notes += _evidence_notes(role, rec, sid is not None, min_dp)

        zyg = zyg_by_var.get(v)
        zyg = int(zyg) if zyg is not None and not pd.isna(zyg) else 0
        origin = origin_label(zyg, context, got["mother"]["state"],
                              got["father"]["state"])
        origins[v] = origin

        if is_low_complexity_indel(v_ref, v_alt):
            notes.append("low_complexity_indel")

        if context == "x_male":
            # Said plainly, because the father's row will look unexamined.
            notes.append("x_linked_hemizygous_father_not_informative")
        elif context == "y_male":
            notes.append("y_linked_mother_not_informative")
        elif context == "unknown_sex":
            notes.append("proband_sex_unknown_sex_chromosome_not_interpretable")

        shares = []
        for sid in sibling_ids:
            rec = scans[sid][v]
            if rec["state"] in CARRY:
                carried = "carries"
            elif rec["state"] in CALLED_NON_CARRIER:
                carried = "not_carried"
            else:
                carried = "unknown"
            shares.append(f"{sid}|{carried}|{meta[sid]['affected']}")

        row = {"varId": v, "trio_origin": origin,
               "sibling_sharing": ";".join(shares),
               "_notes": notes}
        for role in ("mother", "father"):
            rec = got[role]
            sid = parent_of.get(role)
            row[f"{role}_GT"] = rec["GT"]
            row[f"{role}_state"] = rec["state"] if sid else "not_provided"
            row[f"{role}_DP"] = rec["DP"] if rec["DP"] is not None else ""
            row[f"{role}_AD"] = rec["AD"]
            # Carried through because an inherited dominant variant is only a
            # contradiction when the parent who passed it on is unaffected.
            row[f"{role}_affected"] = (meta[sid]["affected"] if sid
                                       else "not_provided")
        rows.append(row)

    # Clustering, once every origin is known. Two apparent de novo variants
    # within CLUSTER_BP are far more likely to be one event written twice
    # than two events, so each names the other and the reader decides.
    dn = sorted((coords[v][0], coords[v][1], v) for v in var_ids
                if origins[v].endswith("de_novo"))
    clustered = {}
    for i, (c1, p1, v1) in enumerate(dn):
        for c2, p2, v2 in dn[i + 1:]:
            if c1 != c2 or p2 - p1 > CLUSTER_BP:
                break
            clustered.setdefault(v1, []).append(v2)
            clustered.setdefault(v2, []).append(v1)

    for row in rows:
        for other in clustered.get(row["varId"], []):
            row["_notes"].append(f"clustered_with:{other}")
        row["trio_note"] = ";".join(row.pop("_notes"))

    return pd.DataFrame(rows)

def is_low_complexity_indel(ref, alt, min_len=4, max_unit=3):
    """
    Whether this indel adds or removes a tandem repeat of a short motif.

    Repeat tracts are where callers disagree most: the number of copies is
    hard to determine from short reads, so two callsets routinely give the
    same locus different lengths without either being wrong about the
    sequence. A de novo call in one is therefore much weaker than the same
    call outside a repeat, and nothing in the parental genotypes shows this -
    only the alleles do.

    Deliberately strict: the inserted or deleted sequence has to be an exact
    tandem repeat of a 1-3 bp motif. That is a statement about the sequence
    rather than a threshold, so there is nothing here to tune.
    """
    if len(ref) == len(alt):
        return False
    body = (ref if len(ref) > len(alt) else alt)[1:]
    if len(body) < min_len:
        return False
    for unit in range(1, max_unit + 1):
        motif = body[:unit]
        if (motif * (len(body) // unit + 1))[:len(body)] == body:
            return True
    return False