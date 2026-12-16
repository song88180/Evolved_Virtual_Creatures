"""``evc3d build``: write the MuJoCo XML scene for a genotype."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence
import xml.etree.ElementTree as ET

from ..genotype_io import load_genotype_from_json
from ..graph_analysis import PhenotypeBuildAbort
from ..match import MatchBuildFailure, build_match
from ..phenotype import PhenotypeBuilder, vec_to_str
from .args import (
    HelpFormatter,
    add_contest_arguments,
    add_environment_arguments,
    add_genotype_argument,
    add_opponent_argument,
    resolve_task_definition,
    validate_opponent,
    validate_task_options,
)

NAME = "build"
DEFAULT_OUTPUT_PATH = Path("generated_creature.xml")


def add_parser(subparsers) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        NAME,
        help="Write the MuJoCo XML for a genotype.",
        description=(
            "Build the MuJoCo MJCF scene for a genotype. The XML contains the "
            "creature and the task's physical environment (gravity, fluid, "
            "floor); it does not contain the controller."
        ),
        formatter_class=HelpFormatter,
    )
    add_genotype_argument(parser, "Source genotype JSON path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Generated MuJoCo XML output path.",
    )
    add_environment_arguments(
        parser, "Task whose physical environment is written into the XML."
    )
    add_contest_arguments(parser, include_opponents=False)
    add_opponent_argument(parser)
    return parser


def validate(args: argparse.Namespace) -> None:
    validate_opponent(args)
    validate_task_options(args)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse ``evc3d build`` options (``argv`` excludes the command name)."""
    from . import parse_args as parse_cli_args

    return parse_cli_args([NAME, *(sys.argv[1:] if argv is None else argv)])


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


def _match_xml(genotype, opponent, definition):
    """Place both roots and include the exact settled joint pose as a keyframe."""
    match = build_match((genotype, opponent), definition)
    failures = match.start()
    if failures:
        raise MatchBuildFailure((failures.get(0), failures.get(1)))
    xml = ET.fromstring(match.mjcf)
    for contestant in match.contestants:
        body = xml.find(f"./worldbody/body[@name='{contestant.builder.root_body_name}']")
        body.set("pos", vec_to_str(match.data.xpos[contestant.root_body_id]))
        body.set("quat", vec_to_str(match.data.xquat[contestant.root_body_id]))
    keys = ET.SubElement(xml, "keyframe")
    ET.SubElement(keys, "key", name="start", qpos=vec_to_str(match.data.qpos))
    ET.indent(xml, space="  ")
    return ET.tostring(xml, encoding="unicode")


def run(args: argparse.Namespace) -> None:
    genotype = load_genotype_from_json(args.genotype)
    definition = resolve_task_definition(args)
    try:
        if definition.rollout_policy.predator_prey or args.opponent is not None:
            opponent = load_genotype_from_json(args.opponent) if args.opponent else genotype
            mjcf = _match_xml(genotype, opponent, definition)
        else:
            mjcf = PhenotypeBuilder(genotype, definition).build()
    except (PhenotypeBuildAbort, MatchBuildFailure) as error:
        print(f"Aborting phenotype construction: {error}")
        raise SystemExit(1) from error
    args.output.write_text(mjcf)
    print(f"Generated MuJoCo model saved to {args.output}")
