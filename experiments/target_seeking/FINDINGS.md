# Target-seeking experiments: findings (December 2026)

The evidence behind the defaults of the light-seeking tasks (`swimming_target`
and `walking_target`, see `evc3d/evolution_tasks/targets.py`). `README.md`
explains how to run the scripts.

## Goal

In both control modes (`graph` and `neural`), more than half of evolution runs
should end with a champion that has evolved eyes and uses their signals: it
moves to a randomly placed light and stays there.

## How success is measured

`measure.py` scores each run's champion on 3 held-out target sets (target
seeds 12345, 777, 31; 18 targets) with the normal physics and with the finer
`--verify-top` physics (RK4, 4 physics steps per control step). A run succeeds
when the champion has at least one eye and its average closure (distance closed
per step toward the light) is above 0.02 m under both. Targets come in opposite
pairs, so a creature that ignores its eyes provably closes at most 0: any
clearly positive closure means it uses them. `reached` is the fraction of
targets reached within 0.1 m, and `speed` the average speed away from the
start.

## Current task defaults

- 6 targets per evaluation in opposite pairs, 0.3 to 2.0 m away (in 3D for
  swimmers, on a horizontal ring at the walker's height for walkers); 10 s
  episodes; new targets every generation.
- Fitness: time-averaged closure / 2.0 m, plus `light_response_weight` (0.10)
  x `pair_separation` / 2.0 m, minus energy (1e-7), angular speed (0.01),
  volume (and height loss for walkers), and a stillness penalty for stopping
  short of the target (`still_weight` 0.05 x `stall_fraction`). No per-body
  penalty.
- `pair_separation`: how far apart the creature ends up for the two targets of
  an opposite pair. A creature that ignores its eyes scores 0 on it; it rewards
  any light-dependent movement and counters the pull toward barely moving.
- `stall_fraction`: after a 2 s grace period, the share of steps on which the
  center of mass moved slower than 0.005 m/s over the last 1 s, before the
  target is first reached (graded, fully at a standstill).
- Eyes: rigid 0.01 m leaf spheres, never the root; eye evolution on by
  default. Neural networks read eyes nearest-first; graph mutation favours eye
  signals (30%) and offers every eye to every part.
- `evc3d evolve` verifies the top creatures (as many as `--elite-count`) with
  RK4 every generation by default.
- Seeds: swimmers `examples/swimmer_eye_graph.json` and
  `examples/swimmer_eye_neural.json`; walkers `examples/walker_eye_graph.json`
  (the swimming graph seed with half-strength legs, since that seed collapses
  under gravity) and `examples/swimmer_eye_neural.json`.

Reproducibility: every experiment below ran with an older stillness penalty
(ending an episode within 0.2 m of the start), replaced on 2026-12-12, and the
ones before 2026-12-10 without verification during evolution. To repeat one
exactly, use a commit from before those dates.

## Swimming: first experiments (8 runs each, 60 creatures x 60 generations)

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

- The light-response reward was the only change that made creatures faster:
  graph speed 3x and targets reached 0.7% to 15% at 0.25. One graph run
  (weight 0.25, seed 1) reached 17 of 18 held-out targets.
- At 0.25, 2 of 8 graph runs earned the reward by swimming away from the light
  (negative closure). At 0.10 that disappeared but most of the speed gain went.
- Swimming first then steering, a ring-to-sphere curriculum and 30 s episodes
  did little: evolution kept choosing slow, cautious creatures.
- Eight short runs per experiment put success rates within about +-1 to 2 runs.

## Swimming: cluster experiments (100 creatures x 100 generations)

- Fading the light-response weight (`fade`, 16 seeds per batch): a fixed 0.10,
  a schedule from 0.25 to 0 (`--light-response-schedule 0.25,0`), and the same
  schedule without the stillness penalty were indistinguishable (12 to 16 of 16
  successes), so 0.10 stayed the default. Re-scored with `implicitfast` x4
  verification, 15 to 16 of 16 passed.
- Verification during evolution (`verify`, graph, 30 seeds each): verified runs
  passed the RK4 check 30/30 against 25/30 without, with the same median eye
  count (8). The unverified runs' higher closure (0.42 vs 0.32 m) came only
  from creatures with more than 4 eyes (0.475 vs 0.339 m; 0.297 vs 0.291 m with
  4 or fewer), consistent with integration error inflating them. Verification
  became the default. Seeds 1-16 reproduced the fade runs byte for byte.

Verification physics: RK4 diverges on very light parts such as the 2 g eyes,
so some champions with many tiny eyes "fail to simulate" under it. Euler with
a 0.0001 s step served as ground truth in a study of known fake swimmers;
`implicitfast` x4 let 3 of 11 of them through, so it is not a trustworthy check
on its own. A local check on 3 graph champions that crashed under RK4 found all
3 genuine under `implicitfast`; one with 192 eyes kept a positive closure but
fell from 0.66 m to 0.26 m, so part of its score depended on coarse
integration.

MuJoCo results can differ slightly between CPU types: compare runs made on the
same kind of machine.

## The stillness penalty: from a travel cutoff to the stall rule (2026-12-12)

The older rule charged up to `still_weight` for ending an episode within 0.2 m
of the start. Creatures learned to travel exactly that far and stop: most runs'
best creatures, swimming and walking, sat for generations at 0.02 m/s (0.2 m
per 10 s), and 4 of the 5 successful graph walkers in a local test dashed for
2-3 s and then stood still for 70-92% of the rest of the episode. The stall
rule charges stopping short of the target at any time instead.

The threshold, 0.005 m/s over 1 s, came from the speeds of generation-0 and
evolved creatures: stopped creatures sit at exactly 0 (swimmers do not drift),
slow generation-0 creatures move at about 0.004-0.006 m/s and get partial
credit, and at 0.01 good evolved swimmers started being penalized.

## walking_target: local tests (8 seeds per mode, 60 x 60, verification on)

| Mode | Stillness rule | Successes | Speed, successes (m/s) | Reached, successes |
|---|---|---|---|---|
| graph | 0.2 m cutoff | 5/8 | 0.050 | 12% |
| graph | stall | 5/8 | 0.062 | 19% |
| neural | 0.2 m cutoff | 7/8 | 0.070 | 11% |
| neural | stall | 6/8 | 0.057 | 9% |

- Under the cutoff, failed graph runs lost their eyes and travelled exactly
  0.2 m. Under the stall rule, runs split into fast walkers (0.07-0.10 m/s,
  including the fastest of both tests) and near-still ones (about 0.005 m/s,
  the new threshold): any movement threshold becomes the cheapest option for
  creatures without working eyes.
- The best graph walker under the cutoff (seed 8, 0.43 m closure) approached
  both targets of every opposite pair on held-out targets: it steers.
- One neural stall-rule champion was disqualified on held-out targets (its
  center of mass dropped too low), a stability failure, not a stalling one.
- Eight seeds cannot separate these rules reliably; a cluster comparison has
  not been run. The walking time limits in `slurm/submit.py` use a guessed 2x
  factor over swimming until measured.
