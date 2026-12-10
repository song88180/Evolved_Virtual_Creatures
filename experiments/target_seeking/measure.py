"""Measure evolved target-task champions (swimming_target, walking_target).

usage: python experiments/target_seeking/measure.py RUN_DIR... [--json OUT]
           [--episode-seconds S] [--verify-integrator RK4|implicitfast|...]
           [--verify-substeps N] [--task TASK]

Each run is scored on the task it was evolved for (the "task" in its
config.json), or on --task.

For each run directory (one ``evc3d evolve`` output), the champion
(``latest_best_genotype.json`` or ``best_genotype.json``) is scored on three
held-out target sets (target seeds evolution never uses) with the task's
default physics and with finer verification physics (by default RK4 with 4
physics steps per control step, as ``evc3d evolve --verify-top``;
``--verify-integrator`` and ``--verify-substeps`` change it). RK4 can diverge on
very light parts such as eyes; ``implicitfast`` handles them stably, so scoring
with both tells integration-error creatures from ones RK4 cannot simulate.
Reported per champion:

* eyes: generated eye count
* closure: mean distance closed per step (m), averaged over the target sets;
  a creature that ignores its eyes cannot score above 0
* reached / within: fraction of targets reached / of time spent within reach
* speed, travel: average speed (m/s) and distance (m) from the start
* success: eyes > 0 and closure > SUCCESS_CLOSURE under both physics
* default_failure / verified_failure: why a check failed to simulate, if it did

The summary gives the success rate and group means.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path

HELD_OUT_SEEDS = (12345, 777, 31)
SUCCESS_CLOSURE = 0.02  # m
VERIFY_SUBSTEPS = 4
VERIFY_INTEGRATOR = "RK4"


def run_task(run: Path) -> str:
    """The task a run was evolved for, from its config.json (swimming_target if absent)."""
    config = run / "config.json"
    if config.exists():
        return json.loads(config.read_text()).get("task") or "swimming_target"
    return "swimming_target"


def champion_path(run: Path) -> Path:
    for name in ("latest_best_genotype.json", "best_genotype.json"):
        if (run / name).exists():
            return run / name
    raise FileNotFoundError(f"No champion genotype in {run}")


def _physics_scores(genotype, definition, environment) -> dict | None:
    from evc3d.evaluation import evaluate_task

    results = [
        evaluate_task(
            genotype,
            definition,
            config=replace(definition.config, target_seed=seed),
            environment=environment,
        )
        for seed in HELD_OUT_SEEDS
    ]
    failed = [r for r in results if r.build_failed or r.disqualified]
    if failed:
        return None, failed[0].failure_reason

    def mean(name):
        return sum(getattr(r, name) for r in results) / len(results)

    return {
        "closure": mean("mean_target_closure"),
        "closure_by_set": [r.mean_target_closure for r in results],
        "reached": mean("target_reached_fraction"),
        "within": mean("time_within_reach_fraction"),
        "speed": mean("average_origin_speed"),
        "travel": mean("origin_distance"),
    }, None




def measure(
    run: str,
    episode_seconds: float | None = None,
    verify_integrator: str = VERIFY_INTEGRATOR,
    verify_substeps: int = VERIFY_SUBSTEPS,
    task: str | None = None,
) -> dict:
    from evc3d.evolution_tasks import task_definition
    from evc3d.genotype_io import load_genotype_from_json
    from evc3d.graph_analysis import count_eye_instances

    definition = task_definition(task or run_task(Path(run)))
    if episode_seconds is not None:
        definition = replace(
            definition, config=replace(definition.config, episode_seconds=episode_seconds)
        )
    genotype = load_genotype_from_json(champion_path(Path(run)))
    fine = replace(
        definition.environment,
        integrator=verify_integrator,
        physics_substeps=definition.environment.physics_substeps * verify_substeps,
    )
    default, default_failure = _physics_scores(genotype, definition, None)
    verified, verified_failure = _physics_scores(genotype, definition, fine)
    eyes = count_eye_instances(genotype)
    success = (
        eyes > 0
        and default is not None
        and verified is not None
        and default["closure"] > SUCCESS_CLOSURE
        and verified["closure"] > SUCCESS_CLOSURE
    )
    return {
        "run": run,
        "task": definition.name,
        "control_mode": genotype.control_mode,
        "eyes": eyes,
        "default": default,
        "verified": verified,
        "verify_physics": f"{verify_integrator} x{verify_substeps}",
        "default_failure": default_failure,
        "verified_failure": verified_failure,
        "success": success,
    }


def _fmt(scores: dict | None) -> str:
    if scores is None:
        return "   failed to simulate                          "
    return (
        f"{scores['closure']:+.3f}  {scores['reached']:.2f}  {scores['within']:.3f}"
        f"  {scores['speed']:.3f}  {scores['travel']:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="evc3d evolve output directories")
    parser.add_argument("--json", type=Path, help="also write all measurements here")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--episode-seconds", type=float, default=None,
                        help="episode length to score with (default: the task's, 10 s)")
    parser.add_argument("--verify-integrator", default=VERIFY_INTEGRATOR,
                        choices=("Euler", "RK4", "implicit", "implicitfast"),
                        help=f"integrator of the verification physics (default: {VERIFY_INTEGRATOR})")
    parser.add_argument("--verify-substeps", type=int, default=VERIFY_SUBSTEPS,
                        help=f"physics steps per control step when verifying (default: {VERIFY_SUBSTEPS})")
    parser.add_argument("--task", default=None,
                        help="score on this task instead of the one each run was evolved for")
    args = parser.parse_args()
    if args.verify_substeps < 1:
        parser.error("--verify-substeps must be at least 1")

    n = len(args.runs)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(measure, args.runs, [args.episode_seconds] * n,
                             [args.verify_integrator] * n, [args.verify_substeps] * n,
                             [args.task] * n))

    print(f"verification physics: {args.verify_integrator}, "
          f"{args.verify_substeps} physics steps per control step")
    print(f"{'run':40s} eyes  default: closure reach within speed travel"
          f"  | verified: closure reach within speed travel  success")
    for row in rows:
        name = os.path.relpath(row["run"])
        print(f"{name[-40:]:40s} {row['eyes']:4d}  {_fmt(row['default'])}  | "
              f"{_fmt(row['verified'])}  {'YES' if row['success'] else 'no'}")
        for which in ("default", "verified"):
            if row[f"{which}_failure"]:
                print(f"{'':40s}   {which} check failed: {row[f'{which}_failure']}")
    successes = [row for row in rows if row["success"]]
    print(f"\nsuccess: {len(successes)}/{len(rows)}")
    for label, group in (("successful", successes),
                         ("all simulated", [r for r in rows if r["default"]])):
        if group:
            means = {
                key: sum(r["default"][key] for r in group) / len(group)
                for key in ("closure", "reached", "within", "speed", "travel")
            }
            print(f"{label} ({len(group)}), default physics: "
                  + ", ".join(f"{k}={v:.3f}" for k, v in means.items()))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
