"""Head-to-head walking contest for control of a cube (Sims, 1994).

Two walkers start on opposite sides of a cube and compete for it. A creature
scores higher the closer it ends to the cube and the farther its opponent ends
from it (``contests.relative_score``, from 0 to 2, 1 for a tie). A creature
wrapped around the cube (touching it from the side opposite its center of mass)
has its distance reduced, so it wins by more than one that only touches it.

The fitness is that score minus the usual penalties for generated bodies,
volume, and control energy. It is the creature's mean over the matches it plays
against other creatures of its generation, so it is relative: it measures
strength against the current population, not progress along a fixed scale.
``contests.ContestConfig`` has the cube and pairing settings; ``evc3d.match``
runs one match and ``evc3d.competition`` pairs the population.
"""

from __future__ import annotations

from dataclasses import dataclass

from .contests import CONTEST_RESULT_FIELDS, ContestConfig, relative_score
from .families import WalkingConfig, walking_environment
from .shared import (
    EvaluationResult,
    RolloutPolicy,
    TaskDefinition,
    excess_volume,
    make_result,
)


@dataclass(frozen=True)
class WalkingCubeEvaluationConfig(ContestConfig, WalkingConfig):
    """Walking settings plus the contest fields of ``ContestConfig``."""


@dataclass(frozen=True)
class WalkingCubeEvaluationResult(EvaluationResult):
    """Result of the cube contest (averaged over the creature's matches)."""

    match_score: float
    cube_distance: float
    opponent_cube_distance: float
    cube_contact: float
    cube_control: float
    build_failed: bool = False
    disqualified: bool = False
    failure_reason: str | None = None


def fitness_callback(config, metrics: dict, opponent_metrics: dict):
    score = relative_score(
        metrics["adjusted_cube_distance"], opponent_metrics["adjusted_cube_distance"]
    )
    fitness = (
        score
        - config.energy_weight * metrics["control_energy"]
        - config.body_count_weight * metrics["body_count"]
        - config.volume_weight
        * excess_volume(metrics["total_volume"], config.volume_penalty_cutoff)
    )
    return make_result(
        WalkingCubeEvaluationResult,
        fitness,
        dict(
            metrics,
            match_score=score,
            opponent_cube_distance=opponent_metrics["cube_distance"],
        ),
    )


TASK_DEFINITION = TaskDefinition(
    name="walking_cube",
    config_type=WalkingCubeEvaluationConfig,
    result_type=WalkingCubeEvaluationResult,
    fitness_callback=fitness_callback,
    rollout_policy=RolloutPolicy(contest=True, horizontal_origin_distance=True),
    environment=walking_environment("walking_cube"),
    title="Head-to-head walking_cube contest",
    result_fields=CONTEST_RESULT_FIELDS,
    order=70,
)
