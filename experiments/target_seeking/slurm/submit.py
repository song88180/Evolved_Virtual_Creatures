"""Submit a target-seeking experiment to Slurm: evolution arrays, then measurement.

usage (from the repository root, on the cluster's login node):
    python experiments/target_seeking/slurm/submit.py EXPERIMENT [--size full|quick]
        [--task swimming_target|walking_target]
        [--seeds 30] [--cpus 8] [--modes graph neural] [--variants v1 v2]
        [--hours H] [--max-parallel N] [--dry-run]

Time limits default to the slowest run observed on the cluster for that mode,
scaled by run size, cores, --verify-top and --episode-seconds, times 2.

Each (variant, mode) is a batch of runs, seeds 1..N, in
runs/target_seeking/EXPERIMENT/<variant>_<mode>/s<seed>; one job array per
mode (modes need different time limits). A measurement job (measure.sbatch)
waits for all arrays and writes measure.txt per batch and summary.txt for the
experiment. Resubmitting skips runs that already have a champion.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = Path("runs/target_seeking")

# Extra evc3d evolve options per variant. The task defaults are light-response
# weight 0.10 and stillness penalty 0.05; evolve verifies the top creatures
# (as many as the elites) with RK4 every generation by default since
# 2026-12-10, so the variants below that ran before then pass
# --no-verify-top to keep their meaning. Note: the variants that ran before
# 2026-12-12 used an older stillness penalty (ending within 0.2 m of the
# start) that no longer exists; re-running them now uses the stall penalty.
NO_VERIFY = ["--no-verify-top"]
VARIANTS = {
    "off": ["--light-response-weight", "0", *NO_VERIFY],
    "w010": NO_VERIFY,
    "w015": ["--light-response-weight", "0.15", *NO_VERIFY],
    "w025": ["--light-response-weight", "0.25", *NO_VERIFY],
    "w010_nostill": ["--still-weight", "0", *NO_VERIFY],
    "fade025": ["--light-response-schedule", "0.25,0", *NO_VERIFY],
    "fade025_nostill": ["--light-response-schedule", "0.25,0", "--still-weight", "0", *NO_VERIFY],
    # The current evolve default: verification on.
    "w010_verify": ["--verify-top"],
}
EXPERIMENTS = {
    "fade": ["w010", "fade025", "fade025_nostill"],
    "weights": ["off", "w010", "w015", "w025"],
    "baseline": ["off", "w010"],
    # Verification during evolution against the same runs without it. Seeds
    # 1-16 of w010 also repeat fade's w010 batch exactly on the same machine.
    "verify": ["w010", "w010_verify"],
}
SIZES = {"quick": (60, 60), "full": (100, 100)}
# Seed genotype per task and mode. The graph eye seed collapses under gravity
# (disqualified on every walking task), so walkers use a copy with its leg
# strokes at half strength.
SEED_GENOTYPES = {
    "swimming_target": {mode: f"examples/swimmer_eye_{mode}.json" for mode in ("graph", "neural")},
    "walking_target": {
        "graph": "examples/walker_eye_graph.json",
        "neural": "examples/swimmer_eye_neural.json",
    },
}
MODES = ("graph", "neural")

# Measured on the cluster (fade experiment, 2026-12-08): the slowest of 48 runs
# of 100 x 100 (10,000 creature-generations, 10 s episodes) on 8 cores. Means
# were 19 min (graph) and 68 min (neural).
SLOWEST_MINUTES_PER_10000_ON_8_CORES = {"graph": 44, "neural": 109}
EXTRA_CORE_EFFICIENCY = 0.75  # speed-up per core beyond 8, roughly
VERIFY_FACTOR = 1.5  # --verify-top re-scores the top creatures with RK4 x4
# Not measured yet: walking episodes settle for 1 s first and simulate floor
# contacts. Recalibrate from the first walking_target runs (sacct).
TASK_TIME_FACTOR = {"swimming_target": 1.0, "walking_target": 2.0}
SAFETY = 2.0
MIN_MINUTES = 30


def time_limit_minutes(mode: str, population: int, generations: int, cpus: int,
                       extra: list[str], task: str = "swimming_target") -> int:
    """Slurm time limit for one run: the slowest observed run, scaled, times SAFETY."""
    minutes = SLOWEST_MINUTES_PER_10000_ON_8_CORES[mode] * population * generations / 10000
    minutes *= TASK_TIME_FACTOR[task]
    cores = cpus if cpus <= 8 else 8 + EXTRA_CORE_EFFICIENCY * (cpus - 8)
    minutes *= 8 / cores
    if "--no-verify-top" not in extra:  # verification is on by default
        minutes *= VERIFY_FACTOR
    if "--episode-seconds" in extra:
        minutes *= float(extra[extra.index("--episode-seconds") + 1]) / 10
    minutes *= SAFETY
    return max(MIN_MINUTES, math.ceil(minutes / 15) * 15)


def slurm_time(minutes: int) -> str:
    return f"{minutes // 60}:{minutes % 60:02d}:00"


def sbatch(args: list[str], dry_run: bool) -> str:
    command = ["sbatch", "--parsable", *args]
    print(" ".join(command))
    if dry_run:
        return "DRYRUN"
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", help=f"one of {', '.join(EXPERIMENTS)}, or a new name with --variants")
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANTS))
    parser.add_argument("--task", default="swimming_target", choices=sorted(SEED_GENOTYPES))
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--size", default="full", choices=sorted(SIZES))
    parser.add_argument("--seeds", type=int, default=30, help="replicate runs per batch (seeds 1..N)")
    parser.add_argument("--cpus", type=int, default=8, help="cores per run")
    parser.add_argument("--mem-per-cpu", default="2G")
    parser.add_argument("--hours", type=float, help="time limit per run, overriding the estimate")
    parser.add_argument("--max-parallel", type=int, help="at most this many array tasks at once")
    parser.add_argument("--dry-run", action="store_true", help="write tables, print sbatch commands, submit nothing")
    args = parser.parse_args()

    variants = args.variants or EXPERIMENTS.get(args.experiment)
    if not variants:
        parser.error(f"unknown experiment {args.experiment!r}: give --variants")
    population, generations = SIZES[args.size]
    # swimming_target experiments keep their original folders; other tasks get
    # the task appended (verify -> verify_walking_target) so they never mix.
    name = args.experiment if args.task == "swimming_target" else f"{args.experiment}_{args.task}"
    out = ROOT / name
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    array_ids = []
    for mode in args.modes:
        lines = [
            "\t".join((str(out / f"{variant}_{mode}" / f"s{seed}"), str(seed),
                       SEED_GENOTYPES[args.task][mode], str(population), str(generations),
                       args.task, " ".join(VARIANTS[variant])))
            for variant in variants
            for seed in range(1, args.seeds + 1)
        ]
        table = out / f"table_{mode}.tsv"
        table.write_text("\n".join(lines) + "\n")
        # One array per mode, so its limit must cover its slowest variant.
        minutes = (
            math.ceil(args.hours * 60) if args.hours
            else max(time_limit_minutes(mode, population, generations, args.cpus, VARIANTS[v], args.task)
                     for v in variants)
        )
        array = f"1-{len(lines)}" + (f"%{args.max_parallel}" if args.max_parallel else "")
        print(f"{args.task} {mode}: {len(lines)} runs ({len(variants)} variants x {args.seeds} seeds), "
              f"{population} x {generations}, {args.cpus} cores, time limit {slurm_time(minutes)}")
        array_ids.append(sbatch([
            f"--array={array}", f"--cpus-per-task={args.cpus}", f"--mem-per-cpu={args.mem_per_cpu}",
            f"--time={slurm_time(minutes)}", f"--job-name=evc3d-{name}-{mode}",
            f"--output={logs}/%x_%A_%a.out", str(HERE / "run_array.sbatch"), str(table),
        ], args.dry_run))

    measure_id = sbatch([
        f"--dependency=afterany:{':'.join(array_ids)}", "--cpus-per-task=32", "--mem-per-cpu=2G",
        # The fade measurement (96 champions, RK4 x4) took 3 minutes.
        "--time=1:00:00", f"--job-name=evc3d-{name}-measure",
        f"--output={logs}/%x_%j.out", str(HERE / "measure.sbatch"), str(out),
    ], args.dry_run)
    print(f"\nevolution arrays: {' '.join(array_ids)}   measurement: {measure_id}")
    print(f"results: {out}/summary.txt once the measurement job ends")
    print("watch with: squeue -u $USER   (sacct -j <id> for finished jobs)")


if __name__ == "__main__":
    main()
