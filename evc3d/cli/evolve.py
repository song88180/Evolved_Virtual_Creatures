"""``evc3d evolve``: run mutation-based evolution for a locomotion task."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import random
import sys
from typing import Sequence

from ..evolution_tasks import task_definition
from ..evolution_tasks.config import INTEGRATORS, EnvironmentFamily
from ..evolution import (
    EvaluatedCreature,
    best_of,
    default_thread_count,
    evaluate_population,
    generation_summary,
    initial_population,
    next_population_with_mutation_flags,
    verify_leading_creatures,
)
from ..genes import CONTROL_MODES
from ..genotype import Genotype
from ..genotype_io import convert_control_mode, load_genotype_from_json
from ..map_elites import (
    DEFAULT_BINS,
    DEFAULT_DESCRIPTOR_RANGES,
    DEFAULT_DESCRIPTORS,
    Archive,
    batch_summary,
    descriptor_axes,
    next_batch,
    verify_candidates,
)
from ..run_artifacts import (
    save_archive,
    save_generation_checkpoint,
    save_run_config,
    save_run_info,
)
from .args import (
    DEFAULT_GENOTYPE_PATH,
    HelpFormatter,
    add_environment_arguments,
    add_contest_arguments,
    add_genotype_argument,
    add_target_arguments,
    add_mutation_arguments,
    add_scoring_arguments,
    mutation_options,
    resolve_eye_evolution,
    resolve_task_definition,
    validate_task_options,
    validate_mutation_arguments,
)
from .run_header import format_run_header

NAME = "evolve"
DEFAULT_RUNS_DIR = Path("runs")
# Physics steps per control step for --verify-top. With RK4, 4 (dt=0.0025)
# was the cheapest setting that rated every known fake swimmer at its
# dt=0.0001 speed; 3 diverges on many otherwise-stable creatures.
DEFAULT_VERIFY_SUBSTEPS = 4
TARGET_RESAMPLE_MODES = ("generation", "fixed")
ALGORITHMS = ("ga", "map-elites")

__all__ = ["DEFAULT_GENOTYPE_PATH", "load_genotype_from_json", "parse_args", "run"]


def add_parser(subparsers) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        NAME,
        help="Run mutation-based evolution.",
        description=(
            "Run mutation-based evolution for swimming, walking, "
            "or flying task variants."
        ),
        formatter_class=HelpFormatter,
    )
    add_genotype_argument(parser, "Seed genotype JSON path (predator in a chase).")
    parser.add_argument(
        "--prey-genotype", type=Path,
        help="Prey seed for walking_predator_prey. (default: use the predator seed)",
    )
    parser.add_argument(
        "--control-mode",
        choices=CONTROL_MODES,
        default=None,
        help=(
            "Controller mode for the run. (default: the seed genotype's "
            "control_mode)"
        ),
    )
    parser.add_argument(
        "--override-control-mode",
        action="store_true",
        help=(
            "Convert the seed genotype to --control-mode when it differs, "
            "discarding the old controller parameters."
        ),
    )
    add_environment_arguments(parser, "Locomotion task used for fitness evaluation.")
    parser.add_argument(
        "--gradual-gravity-change",
        type=_parse_gravity_range,
        default=None,
        metavar="START_GRAVITY,END_GRAVITY",
        help=(
            "For flying evolution, linearly interpolate z gravity from "
            "start to end over generations."
        ),
    )
    add_scoring_arguments(parser, "Evaluation episode duration in seconds.")
    add_target_arguments(parser)
    add_contest_arguments(parser)
    parser.add_argument(
        "--light-response-schedule",
        type=_parse_weight_range,
        default=None,
        metavar="START,END",
        help=(
            "Target tasks: change --light-response-weight linearly from START "
            "to END over the generations, e.g. 0.25,0 to push creatures to move "
            "early and judge them only on reaching the light at the end."
        ),
    )
    parser.add_argument(
        "--target-resample",
        choices=TARGET_RESAMPLE_MODES,
        default=None,
        help=(
            "Target tasks: draw new target positions every generation (from "
            "--seed, --target-seed and the generation), or keep the "
            "--target-seed positions for the whole run. MAP-Elites needs "
            "fixed. (default: generation; fixed with --algorithm map-elites)"
        ),
    )
    add_mutation_arguments(parser)

    group = parser.add_argument_group("evolution")
    group.add_argument(
        "--algorithm",
        choices=ALGORITHMS,
        default="ga",
        help=(
            "ga: generational GA with elites and tournament selection. "
            "map-elites: quality-diversity; keep the fittest creature of each "
            "descriptor cell (see --descriptors) and breed from all of them. "
            "map-elites does not support contest tasks."
        ),
    )
    group.add_argument(
        "--population-size",
        type=int,
        default=100,
        help=(
            "Number of creatures per generation, per role for "
            "walking_predator_prey. With map-elites, the children bred per batch."
        ),
    )
    group.add_argument(
        "--generations",
        type=int,
        default=100,
        help="Number of evolutionary generations after generation zero.",
    )
    group.add_argument(
        "--elite-count",
        type=int,
        default=5,
        help="Number of top creatures copied unchanged into the next generation.",
    )
    group.add_argument(
        "--tournament-size",
        type=int,
        default=4,
        help="Number of candidates sampled when selecting a parent.",
    )
    group.add_argument(
        "--min-mutations",
        type=int,
        default=1,
        help="Minimum genotype mutations applied to each child.",
    )
    group.add_argument(
        "--max-mutations",
        type=int,
        default=5,
        help="Maximum genotype mutations applied to each child.",
    )
    group.add_argument(
        "--initial-mutations",
        type=int,
        default=None,
        help="Mutations used to seed initial variants around the input genotype. "
             "(default: 0 for the default predator and prey cubes, 3 otherwise)",
    )
    group.add_argument(
        "--verify-top",
        type=int,
        nargs="?",
        const=None,
        default=None,
        metavar="N",
        help=(
            "Each generation, re-score the N best creatures with finer physics "
            "(--verify-substeps, --verify-integrator) and rank them by that "
            "score, repeating until the N best are all verified. Blocks "
            "creatures that only score well because of integration error. "
            "On by default; without N, verifies --elite-count creatures. "
            "--verify-top 0 or --no-verify-top turns it off. With map-elites, "
            "any N re-scores every creature about to enter the archive. "
            "(default: --elite-count)"
        ),
    )
    group.add_argument(
        "--no-verify-top",
        dest="verify_top",
        action="store_const",
        const=0,
        help="Do not re-score the best creatures with finer physics (same as --verify-top 0).",
    )
    group.add_argument(
        "--verify-substeps",
        type=int,
        default=DEFAULT_VERIFY_SUBSTEPS,
        help="Multiply the task's physics substeps by this factor when verifying (see --verify-top).",
    )
    group.add_argument(
        "--verify-integrator",
        choices=INTEGRATORS,
        default="RK4",
        help="MuJoCo integrator used when verifying (see --verify-top).",
    )
    group.add_argument(
        "--title",
        default=None,
        help="Title of this evolution run. (default: <task>_<timestamp>)",
    )

    group = parser.add_argument_group(
        "map-elites", "Archive settings for --algorithm map-elites."
    )
    group.add_argument(
        "--descriptors",
        type=_parse_names,
        default=None,
        metavar="NAME[,NAME...]",
        help=(
            "Numeric result fields that define the archive grid, e.g. "
            "body_count,total_volume or body_count,mean_angular_speed. "
            f"(default: {','.join(DEFAULT_DESCRIPTORS)})"
        ),
    )
    group.add_argument(
        "--descriptor-bins",
        type=_parse_bins,
        default=None,
        metavar="N[,N...]",
        help=(
            "Bins per descriptor: one count for all, or one per descriptor. "
            f"(default: {DEFAULT_BINS})"
        ),
    )
    group.add_argument(
        "--descriptor-ranges",
        type=_parse_ranges,
        default=None,
        metavar="LOW:HIGH[,LOW:HIGH...]",
        help=(
            "Value range per descriptor; values outside fall in the edge bins. "
            "Needed for descriptors without a default range. (default: "
            + ", ".join(
                f"{name} {low:g}:{high:g}"
                for name, (low, high) in DEFAULT_DESCRIPTOR_RANGES.items()
            )
            + ")"
        ),
    )
    group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible evolution. (default: random)",
    )
    group.add_argument(
        "--threads",
        type=int,
        default=default_thread_count(),
        help=(
            "Number of concurrent population-evaluation worker processes. "
            "Uses half of the available CPU cores by default."
        ),
    )

    group = parser.add_argument_group("output")
    group.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Run output directory. (default: runs/<task>_<timestamp>)",
    )
    group.add_argument(
        "--latest-best-only",
        action="store_true",
        help=(
            "Keep only latest_best_genotype.json instead of saving a separate "
            "best genotype for every generation."
        ),
    )
    group.add_argument(
        "--save-genotype-every-N",
        dest="save_genotype_every_n",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Save a generation-best genotype checkpoint every N generations. "
            "Conflicts with --latest-best-only. (default: 1)"
        ),
    )
    group.add_argument(
        "--record-mutant-type",
        action="store_true",
        help=(
            "Record per-generation counts of fitter, neutral, and less-fit "
            "actual mutants."
        ),
    )
    return parser


def validate(args: argparse.Namespace) -> None:
    """Raise ValueError when evolution arguments are inconsistent."""
    if args.override_control_mode and args.control_mode is None:
        raise ValueError("--override-control-mode requires --control-mode")
    _validate_algorithm(args)
    if args.population_size < 1:
        raise ValueError("--population-size must be at least 1")
    if args.threads < 1:
        raise ValueError("--threads must be at least 1")
    if args.generations < 0:
        raise ValueError("--generations must be non-negative")
    map_elites = args.algorithm == "map-elites"
    if not map_elites and not 0 <= args.elite_count <= args.population_size:
        raise ValueError("--elite-count must be between 0 and population size")
    if args.tournament_size < 1:
        raise ValueError("--tournament-size must be at least 1")
    if args.min_mutations < 0 or args.max_mutations < args.min_mutations:
        raise ValueError("--max-mutations must be >= --min-mutations >= 0")
    task = task_definition(args.task)
    if args.initial_mutations is None:
        default_cubes = (
            task.rollout_policy.predator_prey
            and args.genotype is None and args.prey_genotype is None
        )
        args.initial_mutations = 0 if default_cubes else 3
    if args.initial_mutations < 0:
        raise ValueError("--initial-mutations must be non-negative")
    if task.rollout_policy.predator_prey and args.start_gap is None:
        # Record the resolved spacing so future replays use this run's gap.
        args.start_gap = task.config.start_gap
    if args.prey_genotype is not None and not task.rollout_policy.predator_prey:
        raise ValueError("--prey-genotype requires walking_predator_prey")
    if task.is_contest:
        # Fitness is relative to the opponents, so there is no score to verify
        # (verification re-scores a creature alone with finer physics).
        if args.verify_top:
            raise ValueError("--verify-top does not apply to contest tasks")
        args.verify_top = 0
    if map_elites:
        # MAP-Elites verifies every archive entrant, so --verify-top is only
        # on (any N > 0) or off (0).
        if args.verify_top is not None and args.verify_top < 0:
            raise ValueError("--verify-top must be non-negative")
        args.verify_top = 1 if args.verify_top is None else min(args.verify_top, 1)
    elif args.verify_top is None:
        # The default and bare --verify-top: verify exactly the creatures kept
        # as elites. Without verification the coarse task physics lets
        # creatures score through integration error (runs/exploit_study).
        args.verify_top = args.elite_count
    if not 0 <= args.verify_top <= args.population_size:
        raise ValueError("--verify-top must be between 0 and population size")
    if args.verify_substeps < 1:
        raise ValueError("--verify-substeps must be at least 1")
    validate_mutation_arguments(args)
    validate_task_options(args)
    # Record the resolved setting, not "task default", in config.json.
    args.eye_evolution = resolve_eye_evolution(args)
    if (
        args.gradual_gravity_change is not None
        and not task_definition(args.task).environment.supports_scheduled_gravity
    ):
        raise ValueError("--gradual-gravity-change is only supported for flying tasks")
    if args.light_response_schedule is not None and not hasattr(
        task_definition(args.task).config, "light_response_weight"
    ):
        raise ValueError("--light-response-schedule needs a target task")
    if args.latest_best_only and args.save_genotype_every_n is not None:
        raise ValueError(
            "--save-genotype-every-N conflicts with --latest-best-only"
        )
    if args.save_genotype_every_n is not None and args.save_genotype_every_n < 1:
        raise ValueError("--save-genotype-every-N must be at least 1")
    if args.save_genotype_every_n is None:
        args.save_genotype_every_n = 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse ``evc3d evolve`` options (``argv`` excludes the command name)."""
    from . import parse_args as parse_cli_args

    return parse_cli_args([NAME, *(sys.argv[1:] if argv is None else argv)])


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


def run(args: argparse.Namespace) -> None:
    """Run the full evolutionary loop and write results to the run directory."""
    from . import user_options

    started = datetime.now()
    run_name = _default_run_name(args.task)
    title = args.title or run_name
    run_dir = args.output_dir or DEFAULT_RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Fix the seed up front so config.json and the header record it even
    # when it was drawn at random.
    if args.seed is None:
        args.seed = random.SystemRandom().randrange(2**32)
    args.title = title
    rng = random.Random(args.seed)

    # Snapshot CLI settings so each run can be reproduced from config.json.
    save_run_config(run_dir, user_options(args))

    seed_genotype = load_genotype_from_json(args.genotype)
    loaded_control_mode = seed_genotype.control_mode
    seed_genotype = _resolve_seed_control_mode(
        seed_genotype, args.control_mode, args.override_control_mode
    )
    definition = resolve_task_definition(args)
    base_environment = definition.environment
    base_config = definition.config
    mutation_kwargs = mutation_options(args)

    chase = definition.rollout_policy.predator_prey
    seeds = [seed_genotype]
    if chase:
        prey_seed = seed_genotype
        if args.prey_genotype is not None:
            prey_seed = _resolve_seed_control_mode(
                load_genotype_from_json(args.prey_genotype),
                args.control_mode, args.override_control_mode,
            )
        seeds.append(prey_seed)
        (run_dir / "prey").mkdir(exist_ok=True)

    # The match scheduler expects predators first. Preserve that order
    # through evaluation, then rank and breed each pool independently.
    population = []
    for seed in seeds:
        population.extend(
            initial_population(
                seed_genotype=seed,
                population_size=args.population_size,
                initial_mutations=args.initial_mutations,
                rng=rng,
                **mutation_kwargs,
            )
        )

    best_so_far: EvaluatedCreature | None = None
    # Environment best_so_far was scored in; with --gradual-gravity-change it
    # can differ from the current generation's, and best_creature.xml must match it.
    best_environment = base_environment
    best_config = base_config  # likewise for per-generation targets
    changed_by_mutation = [False] * len(population)
    # Best fitness of the previous generation; baseline for --record-mutant-type.
    previous_best_fitness = [None] * len(seeds)
    metrics_path = run_dir / "metrics.jsonl"
    # Verification results by genotype key, for --verify-top.
    verification_cache: dict = {}

    header = format_run_header(
        args,
        definition,
        run_dir=run_dir,
        title=title,
        seed_control_mode=seed_genotype.control_mode,
        loaded_control_mode=loaded_control_mode,
        started=started,
        worker_count=args.threads,
    )
    save_run_info(run_dir, header)
    print(header)

    if args.algorithm == "map-elites":
        _run_map_elites(
            args, definition, population, seed_genotype, run_dir, rng, mutation_kwargs
        )
        return

    with (
        ProcessPoolExecutor(max_workers=args.threads) as executor,
        metrics_path.open("w") as metrics_file,
    ):
        for generation in range(args.generations + 1):
            generation_environment = _environment_for_generation(
                base_environment, args, generation
            )
            definition.environment = generation_environment
            generation_config = _config_for_generation(base_config, args, generation)
            targets_changed = generation_config != definition.config
            definition.config = generation_config
            evaluated = evaluate_population(
                population,
                definition,
                executor,
                changed_by_mutation=changed_by_mutation,
            )
            pools = [evaluated]
            if chase:
                pools = [evaluated[:args.population_size], evaluated[args.population_size:]]
            for pool in pools:
                pool.sort(key=lambda creature: creature.fitness, reverse=True)
            verification_simulations = None
            if args.verify_top > 0:
                if args.gradual_gravity_change is not None or targets_changed:
                    # Physics or targets changed, so cached scores are stale.
                    verification_cache.clear()
                verification_simulations = verify_leading_creatures(
                    evaluated,
                    replace(
                        definition,
                        environment=_verification_environment(
                            generation_environment, args
                        ),
                    ),
                    executor,
                    args.verify_top,
                    verification_cache,
                )
            best = pools[0][0]
            # A contest fitness is relative to that generation's opponents, so
            # it cannot be compared across generations: keep the latest best.
            new_best = best_of(None if definition.is_contest else best_so_far, best)
            if new_best is not best_so_far:
                best_environment = generation_environment
                best_config = generation_config
            best_so_far = new_best

            summaries = []
            for index, pool in enumerate(pools):
                champion = pool[0]
                saved_best = champion if index else best_so_far
                summary = generation_summary(
                    generation,
                    pool,
                    saved_best,
                    record_mutant_types=args.record_mutant_type,
                    mutant_baseline_fitness=previous_best_fitness[index],
                )
                previous_best_fitness[index] = champion.fitness
                if verification_simulations is not None:
                    summary["verification_simulations"] = verification_simulations
                summaries.append(summary)
                save_generation_checkpoint(
                    run_dir / "prey" if index else run_dir,
                    generation,
                    champion,
                    saved_best,
                    replace(definition, environment=best_environment, config=best_config),
                    save_generation_history=_should_save_generation_history(
                        generation,
                        args.save_genotype_every_n,
                        latest_best_only=args.latest_best_only,
                    ),
                )
                role = ("predator ", "prey ")[index] if chase else ""
                print(role + _format_generation_progress(generation, champion, summary))

            if chase:
                summaries[0]["prey"] = summaries[1]
            metrics_file.write(json.dumps(summaries[0]) + "\n")
            metrics_file.flush()
            if generation == args.generations:
                break

            population, changed_by_mutation = [], []
            for pool in pools:
                children, flags = next_population_with_mutation_flags(
                    evaluated=pool,
                    population_size=args.population_size,
                    elite_count=args.elite_count,
                    tournament_size=args.tournament_size,
                    min_mutations=args.min_mutations,
                    max_mutations=args.max_mutations,
                    rng=rng,
                    **mutation_kwargs,
                )
                population.extend(children)
                changed_by_mutation.extend(flags)

    if chase:
        print(f"Best predator: {run_dir / 'best_genotype.json'}")
        print(f"Best prey: {run_dir / 'prey/best_genotype.json'}")
    else:
        print(f"Best genotype: {run_dir / 'best_genotype.json'}")
    print(f"Metrics: {metrics_path}")


def _validate_algorithm(args: argparse.Namespace) -> None:
    """Check and resolve the options that depend on --algorithm."""
    map_elites = args.algorithm == "map-elites"
    if not map_elites:
        for option in ("descriptors", "descriptor_bins", "descriptor_ranges"):
            if getattr(args, option) is not None:
                raise ValueError(
                    f"--{option.replace('_', '-')} requires --algorithm map-elites"
                )
        if args.target_resample is None:
            args.target_resample = "generation"
        return
    task = task_definition(args.task)
    if task.is_contest:
        raise ValueError(
            "--algorithm map-elites does not support contest tasks: their "
            "fitness is relative to each generation's opponents"
        )
    if args.gradual_gravity_change is not None:
        raise ValueError("--gradual-gravity-change does not work with --algorithm map-elites")
    if args.light_response_schedule is not None:
        raise ValueError("--light-response-schedule does not work with --algorithm map-elites")
    if args.target_resample == "generation":
        raise ValueError(
            "--algorithm map-elites needs --target-resample fixed: archive "
            "scores must stay comparable across batches"
        )
    args.target_resample = "fixed"
    if args.record_mutant_type:
        raise ValueError("--record-mutant-type does not work with --algorithm map-elites")
    if args.descriptors is None:
        args.descriptors = list(DEFAULT_DESCRIPTORS)
    axes = descriptor_axes(
        args.descriptors,
        task.result_type,
        bins=args.descriptor_bins,
        ranges=args.descriptor_ranges,
    )
    # Record the resolved grid in config.json and the run header.
    args.descriptor_bins = [axis.bins for axis in axes]
    args.descriptor_ranges = [[axis.low, axis.high] for axis in axes]


def _archive_axes(args: argparse.Namespace, definition) -> tuple:
    return descriptor_axes(
        args.descriptors,
        definition.result_type,
        bins=args.descriptor_bins,
        ranges=args.descriptor_ranges,
    )


def _run_map_elites(
    args: argparse.Namespace,
    definition,
    population: list[Genotype],
    seed_genotype: Genotype,
    run_dir: Path,
    rng: random.Random,
    mutation_kwargs: dict,
) -> None:
    """Run MAP-Elites: score a batch, fill the archive, breed the next batch.

    Generation 0 scores the initial population; each later generation scores
    ``--population-size`` children of parents drawn uniformly from the
    archive. With verification on, every creature about to enter the archive
    is first re-scored with the finer physics (see ``verify_candidates``).
    """
    archive = Archive(_archive_axes(args, definition))
    verification_definition = None
    if args.verify_top:
        verification_definition = replace(
            definition,
            environment=_verification_environment(definition.environment, args),
        )
    metrics_path = run_dir / "metrics.jsonl"
    with (
        ProcessPoolExecutor(max_workers=args.threads) as executor,
        metrics_path.open("w") as metrics_file,
    ):
        for generation in range(args.generations + 1):
            evaluated = evaluate_population(population, definition, executor)
            simulations = None
            if verification_definition is not None:
                simulations = verify_candidates(
                    archive, evaluated, verification_definition, executor
                )
            changed = archive.insert_all(evaluated)
            summary = batch_summary(generation, archive, evaluated, changed)
            if simulations is not None:
                summary["verification_simulations"] = simulations
            batch_best = max(evaluated, key=lambda creature: creature.fitness)
            save_generation_checkpoint(
                run_dir,
                generation,
                batch_best,
                archive.best() or batch_best,
                definition,
                save_generation_history=_should_save_generation_history(
                    generation,
                    args.save_genotype_every_n,
                    latest_best_only=args.latest_best_only,
                ),
            )
            save_archive(run_dir, archive, changed)
            print(_format_map_elites_progress(summary))
            metrics_file.write(json.dumps(summary) + "\n")
            metrics_file.flush()
            if generation == args.generations:
                break
            population = next_batch(
                archive,
                args.population_size,
                args.min_mutations,
                args.max_mutations,
                rng,
                seed_genotype,
                **mutation_kwargs,
            )
    print(f"Best genotype: {run_dir / 'best_genotype.json'}")
    print(f"Archive: {run_dir / 'archive' / 'archive.json'}")
    print(f"Metrics: {metrics_path}")


def _format_map_elites_progress(summary: dict) -> str:
    """Return the one-line progress report printed after each MAP-Elites batch."""
    progress = (
        f"gen={summary['generation']:04d} "
        f"batch_best={summary['best_fitness']:.6f} "
        f"best={summary.get('best_ever_fitness', float('nan')):.6f} "
        f"cells={summary['archive_filled']}/{summary['archive_size']} "
        f"({summary['coverage']:.1%}) "
        f"qd={summary['qd_score']:.4f} "
        f"changed={summary['cells_changed']} "
        f"failures={summary['build_failures']} "
        f"disqualified={summary['disqualifications']}"
    )
    if "verification_simulations" in summary:
        progress += f" verified={summary['verification_simulations']}"
    return progress


def _parse_names(value: str) -> list[str]:
    """Parse a comma-separated list of descriptor names."""
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names:
        raise argparse.ArgumentTypeError("--descriptors needs at least one name")
    return names


def _parse_bins(value: str) -> list[int]:
    """Parse one or more comma-separated positive bin counts."""
    try:
        bins = [int(part) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("--descriptor-bins must be integers") from error
    if any(count < 1 for count in bins):
        raise argparse.ArgumentTypeError("--descriptor-bins must be at least 1")
    return bins


def _parse_ranges(value: str) -> list[list[float]]:
    """Parse comma-separated LOW:HIGH descriptor ranges."""
    ranges = []
    for part in value.split(","):
        try:
            low, high = (float(number) for number in part.split(":"))
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "--descriptor-ranges must be LOW:HIGH[,LOW:HIGH...], e.g. 1:21,0:1"
            ) from error
        if not high > low:
            raise argparse.ArgumentTypeError(
                f"--descriptor-ranges needs HIGH > LOW, got {part}"
            )
        ranges.append([low, high])
    return ranges


def _format_generation_progress(
    generation: int,
    best: EvaluatedCreature,
    summary: dict,
) -> str:
    """Return the one-line progress report printed during evolution."""
    progress = (
        f"gen={generation:04d} "
        f"best={best.fitness:.6f} "
        f"genes={summary['best_gene_count']} "
        f"bodies={summary['best_body_count']} "
        f"volume={best.result.total_volume:.6f} "
        f"energy={best.result.control_energy:.6f} "
        f"failures={summary['build_failures']} "
        f"disqualified={summary['disqualifications']}"
    )
    if hasattr(best.result, "contact_fraction"):
        progress += (
            f" contact={best.result.contact_fraction:.1%}"
            f" separation={best.result.mean_separation:.3f}m"
        )
    if "verification_simulations" in summary:
        progress += f" verified={summary['verification_simulations']}"
    if "fitter_mutants" in summary:
        progress += (
            f" fitter={summary['fitter_mutants']}"
            f" neutral={summary['neutral_mutants']}"
            f" less_fit={summary['less_fit_mutants']}"
        )
    return progress


def _parse_gravity_range(value: str) -> tuple[float, float]:
    """Parse START,END gravity values for flying evolution."""
    parts = value.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            "--gradual-gravity-change must be START_GRAVITY,END_GRAVITY"
        )
    try:
        return float(parts[0]), float(parts[1])
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "--gradual-gravity-change values must be numbers"
        ) from error


def _gravity_for_generation(
    gravity_range: tuple[float, float], generation: int, generations: int
) -> float:
    """Return linearly interpolated gravity for a generation."""
    start_gravity, end_gravity = gravity_range
    if generations == 0:
        return start_gravity
    fraction = generation / generations
    return start_gravity + (end_gravity - start_gravity) * fraction


def _environment_for_generation(
    environment: EnvironmentFamily,
    args: argparse.Namespace,
    generation: int,
) -> EnvironmentFamily:
    """Return the environment with any generation-dependent settings."""
    if args.gradual_gravity_change is None:
        return environment
    gravity = _gravity_for_generation(
        args.gradual_gravity_change, generation, args.generations
    )
    return replace(environment, gravity=gravity)


def _config_for_generation(config, args: argparse.Namespace, generation: int):
    """Return the task config with any generation-dependent settings.

    Contest tasks pair their population differently each generation. Target
    tasks draw new targets each generation unless --target-resample is
    ``fixed``. Either seed is derived from the run seed, the configured seed,
    and the generation, so a run is still reproducible.
    """
    if hasattr(config, "pairing_seed"):
        # Contests pair the population anew every generation.
        seed_text = f"{args.seed}:{config.pairing_seed}:{generation}"
        config = replace(config, pairing_seed=random.Random(seed_text).randrange(2**32))
    if not hasattr(config, "target_seed"):
        return config
    if args.light_response_schedule is not None:
        start, end = args.light_response_schedule
        fraction = generation / args.generations if args.generations else 1.0
        config = replace(config, light_response_weight=start + (end - start) * fraction)
    if args.target_resample == "fixed":
        return config
    seed_text = f"{args.seed}:{config.target_seed}:{generation}"
    return replace(config, target_seed=random.Random(seed_text).randrange(2**32))


def _parse_weight_range(value: str) -> tuple[float, float]:
    """Parse START,END light-response weights (each non-negative)."""
    try:
        start, end = (float(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "--light-response-schedule must be START,END, e.g. 0.25,0"
        ) from error
    if start < 0.0 or end < 0.0:
        raise argparse.ArgumentTypeError(
            "--light-response-schedule weights must be non-negative"
        )
    return start, end


def _verification_environment(
    environment: EnvironmentFamily,
    args: argparse.Namespace,
) -> EnvironmentFamily:
    """Return ``environment`` with the finer physics used by --verify-top."""
    return replace(
        environment,
        physics_substeps=environment.physics_substeps * args.verify_substeps,
        integrator=args.verify_integrator,
    )


def _resolve_seed_control_mode(
    genotype: Genotype,
    control_mode: str | None,
    override: bool,
) -> Genotype:
    """Return the seed genotype in the requested controller mode.

    A missing or matching ``control_mode`` keeps the genotype as loaded. A
    mismatch is an error unless ``override`` asks for the seed to be converted.
    """
    if control_mode is None or genotype.control_mode == control_mode:
        return genotype
    if not override:
        raise ValueError(
            f"genotype control_mode {genotype.control_mode!r} does not match "
            f"--control-mode {control_mode!r}; add --override-control-mode to "
            f"convert the seed to {control_mode!r} (its "
            f"{genotype.control_mode} controller parameters are discarded and "
            f"the {control_mode} controller starts from zero)"
        )
    print(
        f"Converting seed genotype control_mode from {genotype.control_mode!r} "
        f"to {control_mode!r}."
    )
    return convert_control_mode(genotype, control_mode)


def _should_save_generation_history(
    generation: int,
    save_genotype_every_n: int,
    *,
    latest_best_only: bool,
) -> bool:
    """Return whether the generation-best genotype checkpoint should be written."""
    return not latest_best_only and generation % save_genotype_every_n == 0


def _default_run_name(task: str) -> str:
    """Return ``<task>_<timestamp>``, the default run directory name and title."""
    return f"{task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _default_run_dir(task: str) -> Path:
    """Return a task-specific timestamped directory under ``runs/``."""
    return DEFAULT_RUNS_DIR / _default_run_name(task)
