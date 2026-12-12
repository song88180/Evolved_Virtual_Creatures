#!/bin/bash
# Measure every batch of an experiment once its evolution arrays have ended.
# Submitted by submit.py with --dependency=afterany:<array ids>, so it runs
# even if some evolution runs failed (those are simply missing).
#
# usage (from the repository root):
#   sbatch [options] measure.sbatch EXPERIMENT_DIR [LABEL [MEASURE_OPTIONS...]]
# Each batch is EXPERIMENT_DIR/<variant>_<mode>/s<seed>; writes measure.txt and
# measure.json into each batch and a summary.txt into EXPERIMENT_DIR. With a
# LABEL (e.g. implicitfast4, from rescore.py), the files are measure_LABEL.* and
# summary_LABEL.txt, and MEASURE_OPTIONS (e.g. --verify-integrator
# implicitfast) go to measure.py, so a re-score never overwrites the original.
# Account and partition: set SBATCH_ACCOUNT and SBATCH_PARTITION (sbatch reads
# them from the environment) or rely on the cluster's defaults.
#SBATCH --job-name=evc3d-measure
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail

EXPERIMENT_DIR=$1
LABEL=${2:-}
shift $(( $# < 2 ? $# : 2 ))
SUFFIX=${LABEL:+_$LABEL}
cd "$SLURM_SUBMIT_DIR"
# Conda's activate/deactivate hooks (e.g. gxx_linux-64's) read unset
# variables, so turn off `set -u` while conda runs.
set +u
if [ -n "${CONDA_SH:-}" ]; then source "$CONDA_SH"; else source "$(conda info --base)/etc/profile.d/conda.sh"; fi
conda activate "${CONDA_ENV:-mujoco}"
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SUMMARY="$EXPERIMENT_DIR/summary$SUFFIX.txt"
: > "$SUMMARY"
for BATCH in "$EXPERIMENT_DIR"/*/; do
    BATCH=${BATCH%/}
    RUNS=()
    for RUN in "$BATCH"/s*; do
        if [ -f "$RUN/latest_best_genotype.json" ]; then RUNS+=("$RUN"); fi
    done
    if [ ${#RUNS[@]} -eq 0 ]; then continue; fi
    python experiments/target_seeking/measure.py "${RUNS[@]}" "$@" \
        --json "$BATCH/measure$SUFFIX.json" --workers "$SLURM_CPUS_PER_TASK" > "$BATCH/measure$SUFFIX.txt"
    {
        echo "== $(basename "$BATCH") (${#RUNS[@]} runs finished)"
        grep -E "^verification physics|^success:|^successful|^all simulated" "$BATCH/measure$SUFFIX.txt" || true
    } >> "$SUMMARY"
done
cat "$SUMMARY"
