# Target-seeking experiments

See `HANDOFF.md` for the goal, the results so far and the next steps.

Scripts for the `swimming_target` evolution experiments (December 2026). Runs
and their measurements go to `runs/target_seeking/` (git-ignored).

- `run_batch.py NAME --seeds 1 2 ... --genotype G [-- EVOLVE ARGS]`: one
  `evc3d evolve` run per seed in parallel (60 creatures, 60 generations,
  1 thread each by default), then `measure.py` on the champions.
- `measure.py RUN_DIR...`: scores each champion on 3 held-out target sets with
  the default and the `--verify-top` physics; success means at least one eye
  and more than 0.02 m average closure under both. `--episode-seconds` changes
  the scored episode length; `--verify-integrator` and `--verify-substeps`
  change the verification physics (default RK4 x4). A check that fails prints
  its reason.
- `slurm/rescore.py EXPERIMENT [--verify-integrator implicitfast]`: re-scores
  every champion of a finished cluster experiment with other verification
  physics, into `summary_<integrator><substeps>.txt` beside the original.
- `slurm/submit.py EXPERIMENT [--task walking_target]`: runs an experiment on
  the Slurm cluster (one job array per mode plus a measurement job); see
  `HANDOFF.md`. Experiments on tasks other than `swimming_target` go to
  `runs/target_seeking/EXPERIMENT_TASK/`.
- `add_eyes.py IN OUT --symmetry xz`: attaches a mirrored pair of eyes to the
  root of an existing genotype (used to seed target-seeking runs from evolved
  `swimming_away` swimmers).

Example, the light-response reward experiment:

```bash
python experiments/target_seeking/run_batch.py L3_graph --seeds 1 2 3 4 5 6 7 8 \
    --genotype examples/swimmer_eye_graph.json -- --light-response-weight 0.10
```

Results so far (8 runs each, 60 by 60): graph baseline 3/8 successes; with
`--light-response-weight` 0.10 (now the task default), 6/8; at 0.25 creatures swim about 3 times faster
and reach 15% of held-out targets instead of under 1%, but 2 of 8 runs learn to
swim away from the light. Neural brains succeed in 7 to 8 of 8 runs in every
setting tried.
