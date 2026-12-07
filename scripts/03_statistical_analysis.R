
#!/usr/bin/env python3

"""
E. coli Phosphonate Genomics

Representative genomic validation procedures:
1. Complementary tBLASTn validation.
2. Genomic organization of phnG-phnM.
3. Genome assembly quality assessment.

These functions document the principal validation
criteria used in the comparative genomic analysis.
"""

GENES = [
    "phnG", "phnH", "phnI", "phnJ",
    "phnK", "phnL", "phnM"
]

MIN_IDENTITY = 80.0
MIN_COVERAGE = 80.0
MAX_EVALUE = 1e-20


# 1. Complementary nucleotide-level validation

def covered_positions(hit):

    positions = set()
    position = int(hit["qstart"])

    for q, s in zip(hit["qseq"], hit["sseq"]):

        if q != "-":

            if s not in ("-", "*"):
                positions.add(position)

            position += 1

    return positions


def query_coverage(hit):

    return (
        100.0 * len(covered_positions(hit))
        / int(hit["qlen"])
    )


def classify_single_hits(hits):

    if not hits:
        return "Not_detected"

    hits = sorted(
        hits,
        key=lambda h: float(h["bitscore"]),
        reverse=True
    )

    strong = [
        h for h in hits
        if float(h["pident"]) >= MIN_IDENTITY
        and float(h["evalue"]) <= MAX_EVALUE
    ]

    qualifying = [
        h for h in strong
        if query_coverage(h) >= MIN_COVERAGE
    ]

    if any("*" not in h["sseq"] for h in qualifying):
        return "Single_HSP"

    if qualifying:
        return "Potential_disruption"

    if strong:
        return "Requires_split_hit_assessment"

    divergent = [
        h for h in hits
        if float(h["pident"]) >= 50
        and query_coverage(h) >= 50
        and float(h["evalue"]) <= MAX_EVALUE
    ]

    if divergent:
        return "Divergent_candidate"

    return "Non_specific_hit"


# 2. Genomic organization and synteny

def classify_synteny(records):

    n = len(records)

    if n == 0:
        return "No_BLASTP_detection"

    contigs = {r["Contig"] for r in records}
    strands = {r["Strand"] for r in records}
    cds_ids = {r["CDS_ID"] for r in records}

    profile = "Complete" if n == 7 else "Partial"

    if len(cds_ids) != n:
        return "Shared_CDS_requires_review"

    if n == 1:
        return "Single_gene_detected"

    if len(contigs) != 1:
        return f"{profile}_multi_contig"

    if len(strands) != 1:
        return f"{profile}_mixed_orientation"

    strand = records[0]["Strand"]

    ordered = sorted(
        records,
        key=lambda r: int(r["Start"]),
        reverse=(strand == "-")
    )

    observed = [r["Gene"] for r in ordered]

    expected = [
        g for g in GENES if g in observed
    ]

    if observed == expected:
        return f"{profile}_canonical_order"

    return f"{profile}_noncanonical_order"


def distance_to_contig_edge(start, end, contig_length):

    return min(
        start - 1,
        contig_length - end
    )


def near_contig_edge(start, end, contig_length):

    return (
        distance_to_contig_edge(
            start, end, contig_length
        ) <= 1000
    )


# 3. Assembly quality assessment

def assembly_metrics(sequences):

    sequences = [
        seq.upper() for seq in sequences
    ]

    lengths = sorted(
        [len(seq) for seq in sequences],
        reverse=True
    )

    if not lengths or min(lengths) == 0:
        raise ValueError("Empty assembly or contig")

    genome_size = sum(lengths)

    canonical_bases = sum(
        seq.count(base)
        for seq in sequences
        for base in "ACGT"
    )

    gc_bases = sum(
        seq.count("G") + seq.count("C")
        for seq in sequences
    )

    if canonical_bases == 0:
        raise ValueError("No canonical nucleotide bases")

    gc_content = (
        100.0 * gc_bases / canonical_bases
    )

    cumulative = 0
    n50 = 0

    for length in lengths:

        cumulative += length

        if cumulative >= genome_size / 2:
            n50 = length
            break

    return {
        "Genome_size_bp": genome_size,
        "GC_percent": gc_content,
        "Contigs": len(lengths),
        "N50": n50
    }


def evaluate_assembly_quality(
    genome_size,
    gc_content,
    contigs,
    ani=None
):

    reasons = []

    if not 4500000 <= genome_size <= 5500000:
        reasons.append("Size_outside_range")

    if not 50.0 <= gc_content <= 51.5:
        reasons.append("GC_outside_range")

    if contigs > 100:
        reasons.append("Too_many_contigs")

    assembly_status = "PASS" if not reasons else "FAIL"

    if ani is None:
        reasons.append("ANI_missing")

    elif ani < 95.0:
        reasons.append("ANI_below95")

    combined_status = "PASS" if not reasons else "REVIEW"

    return {
        "Assembly_QC": assembly_status,
        "Combined_QC": combined_status,
        "Failure_reasons": ";".join(reasons) or "None"
    }
