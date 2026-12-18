"""Argument groups shared by ``evc3d`` subcommands.

Each ``add_*_arguments`` function adds one named group to a subcommand parser.
Task options (environment and scoring) are validated by the task config and
environment themselves, through ``validate_task_options``; other groups have a
``validate_*`` function. Validators raise ``ValueError``, which
``evc3d.cli.parse_args`` reports as a usage error.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import re

from ..evolution_tasks import task_definition, task_names
from ..evolution_tasks.config import (
    CONFIG_FIELD_OPTIONS,
    ENVIRONMENT_FIELD_OPTIONS,
    INTEGRATORS,
)
from ..evolution_tasks.shared import TaskDefinition
from ..genotype import Genotype
from ..genes import MESH_SHAPES


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GENOTYPE_PATH = REPO_ROOT / "examples" / "example_genotype.json"
DEFAULT_TASK = "swimming_x"
DEFAULT_MAX_BODY_COUNT = 500


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Append concrete defaults unless the help text already states one."""

    def _get_help_string(self, action):
        if action.default is None or action.default is argparse.SUPPRESS:
            return action.help
        if action.help and "(default:" in action.help:
            return action.help
        return super()._get_help_string(action)


def add_genotype_argument(parser: argparse.ArgumentParser, help: str) -> None:
    parser.add_argument(
        "--genotype",
        type=Path,
        default=DEFAULT_GENOTYPE_PATH,
        help=(
            f"{help} (default: examples/example_genotype.json, "
            "examples/single_cube_graph.json for walking_predator_prey)"
        ),
    )


def add_environment_arguments(
    parser: argparse.ArgumentParser,
    task_help: str,
    physics_substeps_default: int | None = None,
) -> None:
    """Options that define the simulated world and the generated phenotype.

    ``physics_substeps_default`` sets the subcommand's --physics-substeps
    default; ``None`` keeps the task environment's value.
    """
    group = parser.add_argument_group("environment")
    group.add_argument(
        "--task",
        choices=task_names(),
        default=DEFAULT_TASK,
        help=task_help,
    )
    group.add_argument(
        "--max-body-count",
        type=int,
        default=DEFAULT_MAX_BODY_COUNT,
        help="Maximum number of generated bodies (after recursion and symmetry).",
    )
    group.add_argument(
        "--fluid-density",
        type=float,
        default=None,
        help="Fluid density in kg/m^3. (default: task environment default)",
    )
    group.add_argument(
        "--fluid-viscosity",
        type=float,
        default=None,
        help="Fluid viscosity in Pa*s. (default: task environment default)",
    )
    group.add_argument(
        "--fluid-shape",
        choices=("none", "ellipsoid"),
        default=None,
        help=(
            "MuJoCo fluid shape approximation for creature geoms. "
            "(default: task environment default)"
        ),
    )
    group.add_argument(
        "--fluid-coef",
        type=float,
        nargs=5,
        default=None,
        metavar=("BLUNT", "SLENDER", "ANGULAR", "KUTTA", "MAGNUS"),
        help=(
            "Five MuJoCo fluid coefficients used by creature geoms. "
            "(default: task environment default)"
        ),
    )
    group.add_argument(
        "--physics-substeps",
        type=int,
        default=physics_substeps_default,
        metavar="N",
        help=(
            "Physics steps per control step: MuJoCo advances timestep/N "
            "(e.g. 4 gives dt=0.0025 for the 0.01 s task timestep) while "
            "controllers still update every timestep. "
            + (
                "(default: task environment default, 1)"
                if physics_substeps_default is None
                else f"(default: {physics_substeps_default})"
            )
        ),
    )
    group.add_argument(
        "--integrator",
        choices=INTEGRATORS,
        default=None,
        help=(
            "MuJoCo integrator. RK4 is accurate but can diverge on very light "
            "links; implicitfast is stable. (default: task environment "
            "default, Euler)"
        ),
    )
    group.add_argument(
        "--self-collision",
        action="store_true",
        help=(
            "Enable collisions between non-parent creature bodies; direct "
            "parent-child collisions remain filtered."
        ),
    )


def add_scoring_arguments(
    parser: argparse.ArgumentParser,
    episode_seconds_help: str,
) -> None:
    """Options that only affect how an episode is scored."""
    group = parser.add_argument_group("scoring")
    group.add_argument(
        "--energy-weight", type=float,
        help="Penalty per unit of integrated squared motor effort (predator and prey default 1e-6).",
    )
    group.add_argument(
        "--episode-seconds",
        type=float,
        default=10.0,
        help=episode_seconds_help,
    )
    group.add_argument(
        "--body-count-weight",
        type=float,
        default=None,
        help="Fitness penalty per generated body. (default: task default)",
    )
    group.add_argument(
        "--volume-weight",
        type=float,
        default=None,
        help=(
            "Fitness penalty per cubic meter of generated creature volume. "
            "(default: task default)"
        ),
    )
    group.add_argument(
        "--volume-penalty-cutoff",
        type=float,
        default=None,
        help=(
            "Creature volume in cubic meters allowed without a fitness penalty. "
            "(default: task default)"
        ),
    )
    group.add_argument(
        "--min-body-volume",
        type=float,
        default=None,
        help=(
            "Minimum required volume for each generated body section in cubic meters. "
            "(default: task default)"
        ),
    )
    group.add_argument(
        "--min-total-volume",
        type=float,
        default=None,
        help=(
            "Minimum required total generated creature volume in cubic meters. "
            "(default: task default)"
        ),
    )
    group.add_argument(
        "--max-volume",
        type=float,
        default=None,
        help=(
            "Maximum allowed generated creature volume in cubic meters. "
            "(default: task default)"
        ),
    )
    group.add_argument(
        "--fitness-gain-fraction",
        type=float,
        default=None,
        help=(
            "Blend fraction for controlled-minus-passive flying fitness gain. "
            "(default: task default)"
        ),
    )
    group.add_argument(
        "--upright-error",
        action="store_true",
        help="Enable the root-upright fitness penalty for walking_x tasks.",
    )
    group.add_argument(
        "--disallow-collision",
        action="store_true",
        help=(
            "Assign low fitness if any non-parent creature bodies collide; "
            "self-collision detection is enabled automatically."
        ),
    )


def add_target_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_index: bool = False,
) -> None:
    """Options of light-seeking target tasks (ignored by other tasks).

    ``include_index`` adds --target-index, which picks the one target to show
    (``view``); scoring always runs every target.
    """
    group = parser.add_argument_group("target (swimming_target and walking_target only)")
    group.add_argument(
        "--target-episodes",
        type=int,
        default=None,
        help=(
            "Targets per evaluation, an even number: they come in opposite "
            "pairs. (default: task default)"
        ),
    )
    group.add_argument(
        "--target-distance-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help=(
            "Distance range in meters of targets from the starting center of "
            "mass. (default: task default)"
        ),
    )
    group.add_argument(
        "--target-seed",
        type=int,
        default=None,
        help="Seed of the target positions. (default: task default)",
    )
    group.add_argument(
        "--light-response-weight",
        type=float,
        default=None,
        help=(
            "Reward for ending up in different places for the two targets of "
            "an opposite pair (a creature that ignores its eyes earns 0). "
            "(default: task default, 0.10)"
        ),
    )
    group.add_argument(
        "--still-weight",
        type=float,
        default=None,
        help=(
            "Penalty for stopping short of the target: still_weight times the "
            "share of steps (after --stall-grace-seconds, before the target is "
            "reached) on which the creature moved slower than --stall-min-speed; "
            "0 turns it off. (default: task default, 0.05)"
        ),
    )
    group.add_argument(
        "--stall-min-speed",
        type=float,
        default=None,
        help=(
            "Speed in m/s, over --stall-window-seconds, below which a step "
            "counts as stalled (graded: fully at a standstill); 0 turns the "
            "stall penalty off. (default: task default, 0.005)"
        ),
    )
    group.add_argument(
        "--stall-grace-seconds",
        type=float,
        default=None,
        help=(
            "Seconds at the start of each episode, to get moving, with no "
            "stall penalty. (default: task default, 2.0)"
        ),
    )
    group.add_argument(
        "--stall-window-seconds",
        type=float,
        default=None,
        help=(
            "Window in seconds over which the stall speed is measured (net "
            "center-of-mass movement). (default: task default, 1.0)"
        ),
    )
    group.add_argument(
        "--reach-radius",
        type=float,
        default=None,
        help=(
            "Distance in meters within which the creature counts as at the "
            "target. (default: task default)"
        ),
    )
    if include_index:
        group.add_argument(
            "--target-index",
            type=int,
            default=None,
            help="Which target to show, from 0. (default: 0)",
        )


def add_contest_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_opponents: bool = True,
) -> None:
    """Options of head-to-head contest tasks (ignored by other tasks).

    ``include_opponents`` adds --opponents, the matches each creature plays
    per generation (``evolve``; scoring one match plays exactly one).
    """
    # Resolve the task-specific seed after parsing, preserving explicit paths.
    parser.set_defaults(genotype=None)
    group = parser.add_argument_group("walking contests")
    group.add_argument(
        "--arena-size", type=float,
        help="Side length in meters for walking_predator_prey. (default: 8)",
    )
    if include_opponents:
        group.add_argument(
            "--paired-chase-weight", type=float,
            help="For walking_predator_prey, play each opponent from both sides "
                 "and weight the change in travel toward prey or away from predators. "
                 "Zero plays both sides without the bonus. Omit for a single chase.",
        )
        group.add_argument(
            "--opponents",
            type=int,
            default=None,
            help=(
                "Matches each creature plays per generation, each against a "
                "different creature of the same generation. (default: task "
                "default, 3)"
            ),
        )
    group.add_argument(
        "--cube-size",
        type=float,
        default=None,
        help="Edge length of the cube in meters. (default: task default, 0.4)",
    )
    group.add_argument(
        "--cube-density",
        type=float,
        default=None,
        help="Density of the cube in kg/m^3. (default: task default, 200)",
    )
    group.add_argument(
        "--start-gap",
        type=float,
        default=None,
        help=(
            "Initial gap in meters between predator and prey along X (1.0), "
            "or from each creature to the cube's near face (2.5)."
        ),
    )
    group.add_argument(
        "--control-distance-factor",
        type=float,
        default=None,
        help=(
            "Factor, above 0 and at most 1, applied to the distance of a "
            "creature touching the cube from the side opposite its center of "
            "mass. (default: task default, 0.5)"
        ),
    )
    group.add_argument(
        "--idle-stop-seconds",
        type=float,
        default=None,
        help=(
            "End a match once nothing has moved faster than --idle-speed for "
            "this many seconds; 0 turns it off. (default: task default, 1.0)"
        ),
    )
    group.add_argument(
        "--idle-speed",
        type=float,
        default=None,
        help=(
            "Speed (m/s or rad/s) at or below which nothing counts as moving. "
            "(default: task default, 0.01)"
        ),
    )


def add_opponent_argument(parser: argparse.ArgumentParser) -> None:
    """Option naming the second creature of a contest (``evaluate``, ``view``)."""
    parser.add_argument(
        "--opponent",
        type=Path,
        default=None,
        help=(
            "Contest tasks: genotype JSON path of the creature to compete "
            "against. In walking_predator_prey --genotype is the predator "
            "and --opponent is the prey. (default: the same "
            "genotype, playing against itself)"
        ),
    )


def validate_opponent(args: argparse.Namespace) -> None:
    """Reject --opponent for a task that is not a contest."""
    if args.opponent is not None and not task_definition(args.task).is_contest:
        raise ValueError(f"--opponent only applies to contest tasks, not {args.task}")


def add_mutation_arguments(parser: argparse.ArgumentParser) -> None:
    """Options that restrict which genotype mutations may be applied."""
    group = parser.add_argument_group("mutation")
    group.add_argument(
        "--topology-mutation-rate-min",
        type=float,
        default=Genotype.DEFAULT_TOPOLOGY_MUTATION_RATE_MIN,
        help=(
            "Minimum independent mutation rate for topology-changing mutation "
            "operators."
        ),
    )
    group.add_argument(
        "--disallow-topology-mutations",
        action="store_true",
        help=(
            "Only mutate properties of existing node and connection genes; "
            "do not add, remove, replace, or relink genes."
        ),
    )
    group.add_argument(
        "--disallow-root-mutation",
        action="store_true",
        help="Do not mutate the root node gene.",
    )
    group.add_argument(
        "--allow-slide-joint",
        action="store_true",
        help="Allow mutations to create slide-jointed body parts.",
    )
    group.add_argument(
        "--eye-evolution",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Allow mutations to turn body parts into eyes and back, and to "
            "create fresh eyes. (default: on for target tasks and "
            "walking_predator_prey, off otherwise)"
        ),
    )
    group.add_argument(
        "--eyes-on-root-only",
        action="store_true",
        help=(
            "With eye evolution, only let eyes grow on the root body: a part "
            "can become an eye, and a fresh eye can appear, only on a "
            "connection that leaves the root node gene. Eyes already placed "
            "elsewhere stay."
        ),
    )
    group.add_argument(
        "--mesh-shape",
        choices=MESH_SHAPES,
        default=None,
        help=(
            "Let shape mutations and fresh body parts use this mesh shape "
            "besides box, ellipsoid, capsule and cylinder. radial_mesh: a "
            "42-vertex sphere with one evolvable radius per vertex; hull_mesh: "
            "the convex hull of up to 32 evolvable points; superquadric: "
            "evolvable roundness, taper, bend and twist. (default: none)"
        ),
    )


def validate_mutation_arguments(args: argparse.Namespace) -> None:
    if not 0.0 <= args.topology_mutation_rate_min <= 1.0:
        raise ValueError("--topology-mutation-rate-min must be between 0 and 1")


def resolve_eye_evolution(args: argparse.Namespace) -> bool:
    """Return --eye-evolution, or the task's default when it was not given.

    Subcommands without --task (``mutate``) default to off.
    """
    if args.eye_evolution is not None:
        return args.eye_evolution
    task = getattr(args, "task", None)
    return task_definition(task).allow_eye_evolution if task else False


def mutation_options(args: argparse.Namespace) -> dict:
    """Keyword arguments for ``Genotype.mutation`` from the mutation group."""
    return {
        "allow_topology_mutations": not args.disallow_topology_mutations,
        "allow_slide_joint": args.allow_slide_joint,
        "allow_root_mutation": not args.disallow_root_mutation,
        "topology_mutation_rate_min": args.topology_mutation_rate_min,
        "allow_eye_mutation": resolve_eye_evolution(args),
        "mesh_shape": getattr(args, "mesh_shape", None),
        "eyes_on_root_only": args.eyes_on_root_only,
    }


def resolve_task_definition(args: argparse.Namespace) -> TaskDefinition:
    """Return a private copy of the task definition with CLI overrides applied.

    The registry's definition is shared by everything in the process, so the
    overrides are applied to a copy and never leak into later task lookups.
    """
    return replace(task_definition(args.task)).args_override(args)


def validate_task_options(args: argparse.Namespace) -> None:
    """Build the task definition from parsed options to validate them.

    The task config and environment enforce their own rules; this rewords
    their errors with CLI option names (``max_volume`` -> ``--max-volume``)
    so they can be reported as usage errors.
    """
    try:
        definition = resolve_task_definition(args)
    except ValueError as error:
        raise ValueError(option_message(str(error))) from error
    if getattr(args, "genotype", None) is None:
        args.genotype = (
            REPO_ROOT / "examples" / "single_cube_graph.json"
            if definition.rollout_policy.predator_prey else DEFAULT_GENOTYPE_PATH
        )


def option_message(message: str) -> str:
    """Replace config and environment field names in ``message`` with CLI options."""
    names = (*CONFIG_FIELD_OPTIONS, *ENVIRONMENT_FIELD_OPTIONS)
    for field_name in sorted(names, key=len, reverse=True):
        option = "--" + field_name.replace("_", "-")
        message = re.sub(rf"(?<![\w-]){field_name}\b", option, message)
    return message
