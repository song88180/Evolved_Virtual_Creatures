# Handoff: target-seeking experiments (December 2026)

For whoever continues this work, including a Claude Code session on the
cluster. Read `AGENTS.md` first: it has the project file map, the conda
environment (`mujoco`) and the git workflow (never commit or push without the
owner's approval; propose a commit message and ask).

## Goal

On the `swimming_target` task, in both control modes (`graph` and `neural`),
more than half of evolution runs should end with a champion that has evolved
eye structure and uses the eyes' signals: it swims to a randomly placed light
and stays there.

## How success is measured

`experiments/target_seeking/measure.py` scores each run's champion on 3
held-out target sets (target seeds 12345, 777, 31; 18 targets) with the normal
physics and with the finer `--verify-top` physics (RK4, 4 physics steps per
control step). A run succeeds when the champion has at least one eye and its
average closure (distance closed per step toward the light) is above 0.02 m
under both. Targets come in opposite pairs, so a creature that ignores its
eyes provably closes at most 0: any clearly positive closure means it uses
them. Also look at `reached` (fraction of targets reached within 0.1 m) and
`speed`: the main failure so far is creatures that sense the light but swim too
slowly (2 to 8 cm/s) to reach targets 0.3 to 2.0 m away in 10 s.

## Current task defaults (see `evc3d/evolution_tasks/swimming_target.py`)

- 6 targets per evaluation in opposite pairs, 0.3 to 2.0 m away in 3D; 10 s
  episodes; new targets every generation.
- Fitness: time-averaged closure / 2.0 m, plus `light_response_weight` (0.10)
  x `pair_separation` / 2.0 m, minus energy (1e-7), angular speed (0.01),
  volume, and a stillness penalty for stopping short of the target
  (`still_weight` 0.05 x `stall_fraction`: after a 2 s grace period, the share
  of steps moving slower than 0.005 m/s over 1 s before the target is first
  reached). No per-body penalty. Until 2026-12-12 the stillness penalty was
  for ending within 0.2 m of the start; that rule has been removed, so runs
  made before then (every cluster experiment so far) cannot be reproduced
  exactly with the current code (use a commit from before 2026-12-12).
  Creatures learned to travel exactly 0.2 m and stop: most runs, swimming and
  walking, sat for generations at 0.02 m/s (0.2 m per 10 s), and most
  successful graph walkers dashed for 2-3 s and then stood still. In a local
  walking test (8 seeds per mode, 60 x 60) the stall rule gave the fastest
  walkers (0.10 m/s) but also more near-still failures (about 0.005 m/s);
  success was graph 5/8 (old 5/8) and neural 6/8 (old 7/8).
- `pair_separation`: how far apart the creature ends up for the two targets of
  an opposite pair. A creature that ignores its eyes scores 0 on it; it rewards
  any light-dependent movement and counters the pull toward barely moving.
- Eyes: rigid 0.01 m leaf spheres, never the root; eye evolution on by
  default. Neural networks read eyes nearest-first; graph mutation favours eye
  signals (30%) and offers every eye to every part.
- Seeds: `examples/swimmer_eye_graph.json`, `examples/swimmer_eye_neural.json`.

## Results so far (8 runs each, 60 creatures x 60 generations, development machine)

Means over all 8 runs; closure in m, speed in m/s.

| Mode | Experiment | Options | Successes | Closure | Reached | Speed |
|---|---|---|---|---|---|---|
| graph | Baseline | weight 0 | 3/8 | 0.086 | 0.7% | 0.041 |
| graph | Swim first, then steer | `swimming_away` champion + mirrored eyes (`add_eyes.py`) | 3/8 | 0.084 | 0.0% | 0.036 |
| graph | Ring-to-sphere targets | elevation schedule 0 to 90 (code since removed) | 2/8 | 0.038 | 1.4% | 0.033 |
| graph | 30 s episodes | `--episode-seconds 30` (scored at 10 s) | 5/8 | 0.158 | 0.7% | 0.036 |
| graph | Light-response 0.10 | `--light-response-weight 0.10` (now default) | 6/8 | 0.166 | 2.8% | 0.061 |
| graph | Light-response 0.15 | `--light-response-weight 0.15` | 4/8 | 0.235 | 14.6% | 0.085 |
| graph | Light-response 0.25 | `--light-response-weight 0.25` | 5/8 | 0.130 | 14.6% | 0.131 |
| neural | Baseline | weight 0 | 8/8 | 0.123 | 0.7% | 0.042 |
| neural | Swim first, then steer | as above | 8/8 | 0.199 | 4.2% | 0.059 |
| neural | Light-response 0.25 | `--light-response-weight 0.25` | 7/8 | 0.254 | 0.7% | 0.089 |

What they showed:
- The light-response reward is the only change that made creatures faster:
  graph speed 3x and targets reached 0.7% to 15% at 0.25. One graph run
  (weight 0.25, seed 1) reaches 17 of 18 held-out targets.
- At 0.25, 2 of 8 graph runs earned the reward by swimming away from the light
  (negative closure). At 0.10 that disappeared but most of the speed gain went.
- Swimming first then steering, a ring-to-sphere curriculum and 30 s episodes
  did little: evolution keeps choosing slow, cautious creatures.
- Eight short runs per experiment put success rates within about +-1 to 2 runs.

Caveats: several champions with many tiny eyes "fail to simulate" under the
RK4 verification physics; RK4 is known to diverge on very light parts, so some
of these may be the integrator's weakness rather than cheating. Consider also
verifying with `implicitfast`. MuJoCo results can differ slightly between CPU
types, so rerun a baseline on the cluster instead of comparing with the numbers
above.

## Next steps

1. Fading weight: `--light-response-schedule 0.25,0` (push to move early, judge
   only on reaching the light at the end), against the fixed 0.10 default, and
   fading without the stillness penalty (`--still-weight 0`). This is the
   `fade` experiment in `slurm/submit.py` (run with 16 seeds per batch at
   100 x 100; the default is now 30).
2. Make the clear winner the task default, recording the evidence (a comment
   beside the default and this file), with the owner's approval. The fade
   experiment (16 seeds x 100 x 100) found w010, fade025 and fade025_nostill
   indistinguishable (12 to 16 of 16 successes), so w = 0.10 stays.
2a. Result (2026-12-10): `--verify-top` is now on by default in `evc3d evolve`
   for every task (verifying as many creatures as `--elite-count`;
   `--no-verify-top` or `--verify-top 0` turns it off). In the graph-mode
   `verify` experiment (30 replicates each), verified runs passed the RK4
   check 30/30 against 25/30 without, with the same median eye count (8); the
   unverified runs' higher closure (0.42 vs 0.32 m) came only from creatures
   with more than 4 eyes (0.475 vs 0.339 m; 0.297 vs 0.291 m with 4 or fewer),
   consistent with integration error inflating them. Seeds 1-16 reproduced the
   fade experiment byte for byte. The variants in `slurm/submit.py` that ran
   before this change now pass `--no-verify-top` to keep their meaning.
2b. Verification during evolution: the `verify` experiment
   (`slurm/submit.py verify`) runs w010 with and without `--verify-top` (RK4
   x4 on the top creatures each generation), 30 replicates each per mode; seeds
   1-16 of the plain w010 batches should reproduce fade's exactly. RK4
   diverges on very light parts such as the 2 g eyes, so watch whether it
   pushes evolution away from eyes. Re-score champions with
   `rescore.py EXPERIMENT --verify-integrator Euler --verify-substeps 100`: the
   exploit study (runs/exploit_study/SUMMARY.md) used Euler at dt = 0.0001 as
   ground truth; implicitfast x4 let 3 of 11 known fake swimmers through there,
   so it is not a trustworthy check on its own.
3. Re-score with stable verification physics:
   `python experiments/target_seeking/slurm/rescore.py fade` (implicitfast x4,
   results in `runs/target_seeking/fade/summary_implicitfast4.txt`). A local
   check on 3 graph champions that crashed under RK4 found all 3 genuine under
   implicitfast; two scored identically, while one with 192 eyes kept a
   positive closure but fell from 0.66 m to 0.26 m, so part of its default
   score depended on coarse integration.

## walking_target (added 2026-12-10)

The same task on the walking world: targets on a horizontal ring at the
walker's height, placed after it settles; distances along the floor. Graph runs
start from `examples/walker_eye_graph.json` (the graph eye seed collapses under
gravity on every walking task, so its legs are at half strength); neural runs
from `examples/swimmer_eye_neural.json`. No evolution results yet; time limits
in `submit.py` use a guessed 2x factor over swimming until measured. A tiny
local run hinted that walkers may settle on standing still (a still walker
scores -0.05 from the stillness penalty, above the moving seed's -0.08 with its
height-loss penalty), so check speed and travel in the first results. Run with
`python experiments/target_seeking/slurm/submit.py verify --task walking_target`
(results in `runs/target_seeking/verify_walking_target/`).

## Running on the cluster (Slurm)

Account `sigbio_project19`, partition `sigbio`, 20 nodes of 128 cores and 1 TB
RAM; the cluster is about 3x slower per core than the development machine.

```bash
conda activate mujoco
pip install -e .                       # once, in the clone
python experiments/target_seeking/slurm/submit.py fade --dry-run   # check
python experiments/target_seeking/slurm/submit.py fade             # submit
squeue -u $USER                                                    # watch
cat runs/target_seeking/fade/summary.txt                           # results
```

`submit.py` writes one run table per mode, submits one job array per mode
(one `evc3d evolve` per task, `--threads` = cores per task, default 8) and a
measurement job that waits for both (`afterany`). Time limits come from
the slowest run measured on the cluster with a 2x safety margin: 1.5 h graph
and 3.75 h neural at 100 x 100 on 8 cores (the fade runs took 19 and 68 min on
average, 44 and 109 min at most), 1.5x more with `--verify-top`; `--hours`
overrides. Resubmitting skips runs that
already have a champion, so a timed-out batch can simply be submitted again.
`slurm/rescore.py EXPERIMENT` re-scores a finished experiment with other
verification physics without overwriting the original measurement.
Run Claude Code on the login node only to submit and watch jobs: never run
evolution there.
