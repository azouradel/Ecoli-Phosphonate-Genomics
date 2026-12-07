
#!/usr/bin/env python3

"""
E. coli Phosphonate Genomics

Representative workflow for corrected BLASTP coverage,
best-hit selection and genome-level detection profiles.

Input: final BLASTP alignment files, including uncapped
PhnK and PhnL alignments.

Output: genome-level binary detection matrix.
"""

import argparse
import csv
from pathlib import Path

GENES = [
    "aroA", "phnG", "phnH", "phnI",
    "phnJ", "phnK", "phnL", "phnM"
]

MIN_IDENTITY = 80.0
MIN_COVERAGE = 80.0
MAX_EVALUE = 1e-20

COLUMNS = [
    "qseqid", "sseqid", "pident", "length",
    "mismatch", "gapopen", "qstart", "qend",
    "qlen", "sstart", "send", "slen",
    "evalue", "bitscore", "qseq", "sseq"
]


def corrected_coverage(qseq, sseq, qlen):

    qseq = qseq.upper()
    sseq = sseq.upper()

    if len(qseq) != len(sseq) or qlen <= 0:
        raise ValueError("Invalid alignment")

    valid = sum(
        1 for q, s in zip(qseq, sseq)
        if q not in "-*X" and s not in "-*X"
    )

    coverage = 100.0 * valid / qlen

    if not 0 <= coverage <= 100:
        raise ValueError("Invalid coverage")

    return coverage


def process_hits(filepath):

    best = {}

    with filepath.open() as handle:

        reader = csv.reader(handle, delimiter="\t")

        for row in reader:

            if not row:
                continue

            if len(row) != 16:
                raise ValueError(
                    f"Invalid BLASTP row: {filepath}"
                )

            hit = dict(zip(COLUMNS, row))
            gene = hit["qseqid"].split("_")[0]

            if gene not in GENES:
                continue

            identity = float(hit["pident"])
            evalue = float(hit["evalue"])
            bitscore = float(hit["bitscore"])

            coverage = corrected_coverage(
                hit["qseq"],
                hit["sseq"],
                float(hit["qlen"])
            )

            if (
                identity >= MIN_IDENTITY
                and coverage >= MIN_COVERAGE
                and evalue <= MAX_EVALUE
            ):

                rank = (
                    bitscore,
                    coverage,
                    identity,
                    -evalue
                )

                if gene not in best or rank > best[gene]:
                    best[gene] = rank

    return best


def classify_profile(presence):

    count = sum(presence[g] for g in GENES[1:])

    if count == 7:
        return "Complete"

    if count == 0:
        return "Absent"

    return "Partial"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--genome-list", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()

    genomes = [
        Path(line.strip()).name.removesuffix(".fna")
        for line in args.genome_list.read_text().splitlines()
        if line.strip()
    ]

    if len(genomes) != len(set(genomes)):
        raise ValueError("Duplicate genome identifiers")

    for genome in genomes:

        filepath = (
            args.raw_dir /
            f"{genome}.glyphosate.blastp.tsv"
        )

        if not filepath.is_file():
            raise FileNotFoundError(filepath)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with args.output.open("w", newline="") as handle:

        columns = (
            ["Genome_ID"] +
            GENES +
            ["phn_status"]
        )

        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            delimiter="\t"
        )

        writer.writeheader()

        for genome in genomes:

            filepath = (
                args.raw_dir /
                f"{genome}.glyphosate.blastp.tsv"
            )

            best = process_hits(filepath)

            presence = {
                gene: int(gene in best)
                for gene in GENES
            }

            writer.writerow({
                "Genome_ID": genome,
                **presence,
                "phn_status": classify_profile(presence)
            })

    print(f"Processed genomes: {len(genomes)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
