
#!/usr/bin/env bash

# E. coli Phosphonate Genomics
# Representative gene detection workflow
# Requirements: Prodigal and NCBI BLAST+

set -euo pipefail

ASSEMBLY="${1:?Provide genome assembly FASTA}"
REFERENCE="${2:?Provide reference protein FASTA}"
OUTDIR="${3:-results}"
MODE="${4:-blastp}"

mkdir -p "$OUTDIR"

GENOME=$(basename "$ASSEMBLY")
GENOME="${GENOME%.*}"

# 1. Protein prediction

prodigal \
    -i "$ASSEMBLY" \
    -a "$OUTDIR/${GENOME}.faa" \
    -d "$OUTDIR/${GENOME}.genes.fna" \
    -f gff \
    -o "$OUTDIR/${GENOME}.gff" \
    -p single \
    -q

# 2. Protein-based detection

blastp \
    -query "$REFERENCE" \
    -subject "$OUTDIR/${GENOME}.faa" \
    -evalue 1e-10 \
    -seg yes \
    -max_target_seqs 20 \
    -num_threads 1 \
    -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend qlen sstart send slen evalue bitscore qseq sseq" \
    -out "$OUTDIR/${GENOME}.blastp.tsv"

# 3. Complementary nucleotide-level validation
# Run for selected genomes with apparent gene absences.

if [[ "$MODE" == "validate" ]]; then

    tblastn \
        -query "$REFERENCE" \
        -subject "$ASSEMBLY" \
        -evalue 1e-5 \
        -seg yes \
        -db_gencode 11 \
        -outfmt "6 qseqid sseqid pident length qlen slen qstart qend sstart send sframe mismatch gapopen evalue bitscore qcovhsp qseq sseq" \
        -out "$OUTDIR/${GENOME}.tblastn.tsv"

fi

echo "Gene detection completed: $GENOME"
