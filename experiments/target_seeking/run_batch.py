"""Launch one ``evc3d evolve`` run per seed in parallel, then measure them.

usage: python experiments/target_seeking/run_batch.py NAME --seeds 1 2 3 \
           [--genotype G | --genotype-pattern 'dir/s{seed}.json'] [-- EVOLVE ARGS...]

Runs go to runs/target_seeking/NAME/s<seed> (runs/ is git-ignored), logs to
runs/target_seeking/NAME/s<seed>.log, and the measurement (measure.py) to
runs/target_seeking/NAME/measure.txt and measure.json. A run whose output
already has a champion is not repeated.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path("runs/target_seeking")
DEFAULT_ARGS = ("--population-size", "60", "--generations", "60", "--threads", "1")


def main() -> None:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--genotype", help="seed genotype for every run")
    parser.add_argument("--genotype-pattern", help="per-run seed genotype, with {seed}")
    parser.add_argument("--task", default="swimming_target")
    parser.add_argument("--no-measure", action="store_true")
    args = parser.parse_args(argv)
    if (args.genotype is None) == (args.genotype_pattern is None):
        parser.error("give exactly one of --genotype and --genotype-pattern")

    out = ROOT / args.name
    out.mkdir(parents=True, exist_ok=True)
    processes = []
    for seed in args.seeds:
        run_dir = out / f"s{seed}"
        if (run_dir / "latest_best_genotype.json").exists():
            continue
        genotype = args.genotype or args.genotype_pattern.format(seed=seed)
        command = [
            sys.executable, "-m", "evc3d", "evolve", "--task", args.task,
            "--genotype", genotype, "--seed", str(seed), "--latest-best-only",
            "--output-dir", str(run_dir), *DEFAULT_ARGS, *extra,
        ]
        log = open(out / f"s{seed}.log", "w")
        processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
    failed = sum(process.wait() != 0 for process in processes)
    if failed:
        print(f"{failed} run(s) failed; see the logs in {out}")
    if args.no_measure or not args.task.endswith("_target"):  # only target tasks are measured
        return
    runs = [str(out / f"s{seed}") for seed in args.seeds if (out / f"s{seed}").exists()]
    measured = subprocess.run(
        [sys.executable, "experiments/target_seeking/measure.py", *runs,
         "--json", str(out / "measure.json")],
        capture_output=True, text=True,
    )
    (out / "measure.txt").write_text(measured.stdout + measured.stderr)
    print(measured.stdout + measured.stderr)


if __name__ == "__main__":
    main()
