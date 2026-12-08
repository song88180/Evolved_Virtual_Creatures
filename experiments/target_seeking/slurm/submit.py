"""Submit a target-seeking experiment to Slurm: evolution arrays, then measurement.

usage (from the repository root, on the cluster's login node):
    python experiments/target_seeking/slurm/submit.py EXPERIMENT [--size full|quick]
        [--seeds 16] [--cpus 8] [--modes graph neural] [--variants v1 v2]
        [--hours H] [--max-parallel N] [--dry-run]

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

# Extra evc3d evolve options per variant; [] is the task default
# (light-response weight 0.10, stillness penalty 0.05).
VARIANTS = {
    "off": ["--light-response-weight", "0"],
    "w010": [],
    "w015": ["--light-response-weight", "0.15"],
    "w025": ["--light-response-weight", "0.25"],
    "w010_nostill": ["--still-weight", "0"],
    "fade025": ["--light-response-schedule", "0.25,0"],
    "fade025_nostill": ["--light-response-schedule", "0.25,0", "--still-weight", "0"],
}
EXPERIMENTS = {
    "fade": ["w010", "fade025", "fade025_nostill"],
    "weights": ["off", "w010", "w015", "w025"],
    "baseline": ["off", "w010"],
}
SIZES = {"quick": (60, 60), "full": (100, 100)}
SEED_GENOTYPES = {mode: f"examples/swimmer_eye_{mode}.json" for mode in ("graph", "neural")}

# Measured on the development machine: hours for one 60 x 60 run (3600
# creature-generations, 10 s episodes) on one core, with all cores busy.
LOCAL_HOURS_PER_3600 = {"graph": 1.2, "neural": 2.5}
SERVER_SLOWDOWN = 3.0  # the cluster is about 3x slower per core
PARALLEL_EFFICIENCY = 0.6  # evaluation speed-up per added core, roughly
SAFETY = 2.0


def time_limit_hours(mode: str, population: int, generations: int, cpus: int) -> int:
    work = LOCAL_HOURS_PER_3600[mode] * population * generations / 3600
    speedup = 1.0 if cpus == 1 else cpus * PARALLEL_EFFICIENCY
    return max(1, math.ceil(work * SERVER_SLOWDOWN / speedup * SAFETY))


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
    parser.add_argument("--modes", nargs="+", default=["graph", "neural"], choices=sorted(SEED_GENOTYPES))
    parser.add_argument("--size", default="full", choices=sorted(SIZES))
    parser.add_argument("--seeds", type=int, default=16, help="runs per batch (seeds 1..N)")
    parser.add_argument("--cpus", type=int, default=8, help="cores per run")
    parser.add_argument("--mem-per-cpu", default="2G")
    parser.add_argument("--hours", type=int, help="time limit per run, overriding the estimate")
    parser.add_argument("--max-parallel", type=int, help="at most this many array tasks at once")
    parser.add_argument("--dry-run", action="store_true", help="write tables, print sbatch commands, submit nothing")
    args = parser.parse_args()

    variants = args.variants or EXPERIMENTS.get(args.experiment)
    if not variants:
        parser.error(f"unknown experiment {args.experiment!r}: give --variants")
    population, generations = SIZES[args.size]
    out = ROOT / args.experiment
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    array_ids = []
    for mode in args.modes:
        lines = [
            "\t".join((str(out / f"{variant}_{mode}" / f"s{seed}"), str(seed), SEED_GENOTYPES[mode],
                       str(population), str(generations), " ".join(VARIANTS[variant])))
            for variant in variants
            for seed in range(1, args.seeds + 1)
        ]
        table = out / f"table_{mode}.tsv"
        table.write_text("\n".join(lines) + "\n")
        hours = args.hours or time_limit_hours(mode, population, generations, args.cpus)
        array = f"1-{len(lines)}" + (f"%{args.max_parallel}" if args.max_parallel else "")
        print(f"{mode}: {len(lines)} runs ({len(variants)} variants x {args.seeds} seeds), "
              f"{population} x {generations}, {args.cpus} cores, time limit {hours} h")
        array_ids.append(sbatch([
            f"--array={array}", f"--cpus-per-task={args.cpus}", f"--mem-per-cpu={args.mem_per_cpu}",
            f"--time={hours}:00:00", f"--job-name=evc3d-{args.experiment}-{mode}",
            f"--output={logs}/%x_%A_%a.out", str(HERE / "run_array.sbatch"), str(table),
        ], args.dry_run))

    measure_id = sbatch([
        f"--dependency=afterany:{':'.join(array_ids)}", "--cpus-per-task=32", "--mem-per-cpu=2G",
        "--time=6:00:00", f"--job-name=evc3d-{args.experiment}-measure",
        f"--output={logs}/%x_%j.out", str(HERE / "measure.sbatch"), str(out),
    ], args.dry_run)
    print(f"\nevolution arrays: {' '.join(array_ids)}   measurement: {measure_id}")
    print(f"results: {out}/summary.txt once the measurement job ends")
    print("watch with: squeue -u $USER   (sacct -j <id> for finished jobs)")


if __name__ == "__main__":
    main()
