#!/bin/bash
# Measure every batch of an experiment once its evolution arrays have ended.
# Submitted by submit.py with --dependency=afterany:<array ids>, so it runs
# even if some evolution runs failed (those are simply missing).
#
# usage (from the repository root): sbatch [options] measure.sbatch EXPERIMENT_DIR
# Each batch is EXPERIMENT_DIR/<variant>_<mode>/s<seed>; writes measure.txt and
# measure.json into each batch and a summary.txt into EXPERIMENT_DIR.
#SBATCH --account=sigbio_project19
#SBATCH --partition=sigbio
#SBATCH --job-name=evc3d-measure
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail

EXPERIMENT_DIR=$1
cd "$SLURM_SUBMIT_DIR"
if [ -n "${CONDA_SH:-}" ]; then source "$CONDA_SH"; else source "$(conda info --base)/etc/profile.d/conda.sh"; fi
conda activate "${CONDA_ENV:-mujoco}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SUMMARY="$EXPERIMENT_DIR/summary.txt"
: > "$SUMMARY"
for BATCH in "$EXPERIMENT_DIR"/*/; do
    BATCH=${BATCH%/}
    RUNS=()
    for RUN in "$BATCH"/s*; do
        if [ -f "$RUN/latest_best_genotype.json" ]; then RUNS+=("$RUN"); fi
    done
    if [ ${#RUNS[@]} -eq 0 ]; then continue; fi
    python experiments/target_seeking/measure.py "${RUNS[@]}" \
        --json "$BATCH/measure.json" --workers "$SLURM_CPUS_PER_TASK" > "$BATCH/measure.txt"
    {
        echo "== $(basename "$BATCH") (${#RUNS[@]} runs finished)"
        grep -E "^success:|^successful|^all simulated" "$BATCH/measure.txt" || true
    } >> "$SUMMARY"
done
cat "$SUMMARY"
