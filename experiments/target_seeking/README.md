# Target-seeking experiments

Scripts for the evolution experiments on the light-seeking tasks
(`swimming_target`, `walking_target`). `FINDINGS.md` has the results and the
evidence behind the task defaults. Runs and their measurements go to
`runs/target_seeking/` (git-ignored). Run everything from the repository root
in the `mujoco` conda environment.

## Local runs

- `run_batch.py NAME --seeds 1 2 ... --genotype G [--task T] [-- EVOLVE ARGS]`:
  one `evc3d evolve` run per seed in parallel (60 creatures, 60 generations,
  1 thread each by default), then `measure.py` on the champions.
- `measure.py RUN_DIR...`: scores each champion on 3 held-out target sets with
  the default and the `--verify-top` physics; success means at least one eye
  and more than 0.02 m average closure under both. The task comes from each
  run's `config.json` (`--task` overrides it). `--episode-seconds` changes the
  scored episode length; `--verify-integrator` and `--verify-substeps` change
  the verification physics (default RK4 x4). A check that fails prints its
  reason.
- `add_eyes.py IN OUT --symmetry xz`: attaches a mirrored pair of eyes to the
  root of an existing genotype (used to seed target-seeking runs from evolved
  `swimming_away` swimmers).

Example, the light-response reward experiment:

```bash
python experiments/target_seeking/run_batch.py L3_graph --seeds 1 2 3 4 5 6 7 8 \
    --genotype examples/swimmer_eye_graph.json -- --light-response-weight 0.10
```

## Slurm cluster

`slurm/submit.py EXPERIMENT [--task walking_target]` runs a named experiment
(`EXPERIMENTS` in the script: variants of evolve options, 30 seeds per variant
and mode by default) as one job array per mode plus a measurement job that
waits for both (`afterany`). Results go to `runs/target_seeking/EXPERIMENT/`
(`EXPERIMENT_TASK/` for tasks other than `swimming_target`), with a
`summary.txt` once measured.

```bash
conda activate mujoco
pip install -e .                       # once, in the clone
export SBATCH_ACCOUNT=<account> SBATCH_PARTITION=<partition>   # if your cluster needs them
python experiments/target_seeking/slurm/submit.py fade --dry-run   # check
python experiments/target_seeking/slurm/submit.py fade             # submit
squeue -u $USER                                                    # watch
cat runs/target_seeking/fade/summary.txt                           # results
```

- The batch scripts (`slurm/run_array.sbatch`, `slurm/measure.sbatch`) set no
  account or partition: `sbatch` takes them from `SBATCH_ACCOUNT` and
  `SBATCH_PARTITION`, or uses the cluster's defaults. `CONDA_ENV` (default
  `mujoco`) and `CONDA_SH` (path to `conda.sh`, if `conda` is not on the batch
  `PATH`) choose the environment.
- Each array task runs one `evc3d evolve` with `--threads` = cores per task
  (default 8). Time limits come from the slowest runs measured on one cluster
  (44 min graph and 109 min neural at 100 x 100 on 8 cores) with a 2x safety
  margin, 1.5x more with verification and 2x for walking (a guess); `--hours`
  overrides. Resubmitting skips runs that already have a champion, so a
  timed-out batch can simply be submitted again.
- `slurm/rescore.py EXPERIMENT [--verify-integrator implicitfast]` re-scores
  every champion of a finished experiment with other verification physics,
  into `summary_<integrator><substeps>.txt` beside the original.
- Submit and watch jobs from the login node; never run evolution there.
