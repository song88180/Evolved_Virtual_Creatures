"""Re-score every champion of a finished experiment with other verification physics.

usage (from the repository root, on the cluster's login node):
    python experiments/target_seeking/slurm/rescore.py EXPERIMENT
        [--verify-integrator implicitfast] [--verify-substeps 4]
        [--cpus 32] [--hours 6] [--dry-run]

Submits measure.sbatch for runs/target_seeking/EXPERIMENT with a label such as
``implicitfast4``, so the results go to measure_implicitfast4.txt/.json in each
batch and summary_implicitfast4.txt in the experiment, next to the original
RK4 measurement. Compare the two: a champion that fails under RK4 but scores
well under implicitfast is genuine (RK4 cannot simulate its light parts); one
that fails under both depends on integration error.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = Path("runs/target_seeking")
INTEGRATORS = ("Euler", "RK4", "implicit", "implicitfast")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", help="a finished experiment in runs/target_seeking")
    parser.add_argument("--verify-integrator", default="implicitfast", choices=INTEGRATORS)
    parser.add_argument("--verify-substeps", type=int, default=4)
    parser.add_argument("--cpus", type=int, default=32)
    parser.add_argument("--mem-per-cpu", default="2G")
    parser.add_argument("--hours", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true", help="print the sbatch command only")
    args = parser.parse_args()

    out = ROOT / args.experiment
    if not out.is_dir():
        parser.error(f"{out} does not exist: run this from the repository root")
    label = f"{args.verify_integrator.lower()}{args.verify_substeps}"
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    command = [
        "sbatch", "--parsable", f"--cpus-per-task={args.cpus}",
        f"--mem-per-cpu={args.mem_per_cpu}", f"--time={args.hours}:00:00",
        f"--job-name=evc3d-{args.experiment}-rescore-{label}",
        f"--output={logs}/%x_%j.out", str(HERE / "measure.sbatch"), str(out), label,
        "--verify-integrator", args.verify_integrator,
        "--verify-substeps", str(args.verify_substeps),
    ]
    print(" ".join(command))
    if args.dry_run:
        return
    job = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    print(f"submitted job {job.split(';')[0]}; results: {out}/summary_{label}.txt")
    print("compare with the original RK4 measurement in summary.txt")


if __name__ == "__main__":
    main()
