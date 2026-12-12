#!/bin/bash
# One evc3d evolve run per array task. Submitted by submit.py, which writes the
# run table and sets the array size, CPUs, time limit and log paths.
#
# usage (from the repository root): sbatch [options] run_array.sbatch TABLE
# TABLE lines: RUN_DIR <tab> SEED <tab> GENOTYPE <tab> POPULATION <tab> GENERATIONS <tab> TASK <tab> EXTRA_ARGS
# (evolve verifies the top creatures by default; EXTRA_ARGS may hold --no-verify-top)
#
# Environment: CONDA_ENV (default mujoco); CONDA_SH to point at conda.sh if
# `conda` is not on the batch PATH.
# Account and partition: set SBATCH_ACCOUNT and SBATCH_PARTITION (sbatch reads
# them from the environment) or rely on the cluster's defaults.
#SBATCH --job-name=evc3d-target
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail

TABLE=$1
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TABLE")
IFS=$'\t' read -r RUN_DIR SEED GENOTYPE POPULATION GENERATIONS TASK EXTRA <<< "$LINE"

cd "$SLURM_SUBMIT_DIR"
if [ -f "$RUN_DIR/latest_best_genotype.json" ]; then
    echo "$RUN_DIR already has a champion; skipping."
    exit 0
fi

# Conda's activate/deactivate hooks (e.g. gxx_linux-64's) read unset
# variables, so turn off `set -u` while conda runs.
set +u
if [ -n "${CONDA_SH:-}" ]; then source "$CONDA_SH"; else source "$(conda info --base)/etc/profile.d/conda.sh"; fi
conda activate "${CONDA_ENV:-mujoco}"
set -u
# Each evaluation worker process should use one core.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "host $(hostname)  run $RUN_DIR  seed $SEED  cpus $SLURM_CPUS_PER_TASK  start $(date)"
# EXTRA is deliberately unquoted: it holds several command-line options.
# shellcheck disable=SC2086
python -m evc3d evolve --task "$TASK" \
    --genotype "$GENOTYPE" --seed "$SEED" \
    --population-size "$POPULATION" --generations "$GENERATIONS" \
    --threads "$SLURM_CPUS_PER_TASK" --latest-best-only \
    --output-dir "$RUN_DIR" $EXTRA
echo "done $(date)"
