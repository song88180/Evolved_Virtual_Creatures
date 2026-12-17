"""Coevolution of a pursuing walker and an escaping walker in a closed arena.

The predator is always the first contestant. Contact time dominates the score.
Mean horizontal separation gives a gradient even before the first catch.
Each role pays for its own effort and morphology.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .contests import DEFAULT_OPPONENTS, _validate_match_settings
from .families import WalkingConfig, walking_environment
from .shared import (
    EvaluationResult,
    ResultField,
    RolloutPolicy,
    TaskDefinition,
    excess_volume,
    make_result,
)


@dataclass(frozen=True)
class WalkingPredatorPreyEvaluationConfig(WalkingConfig):
    """Arena dimensions in meters and the shared contest settling and pairing rules."""

    arena_size: float = 8.0
    start_gap: float = 1.0
    energy_weight: float = 1e-6
    rest_speed: float = 0.1
    max_settle_seconds: float = 6.0
    max_settle_drift: float = 1.0
    opponents: int = DEFAULT_OPPONENTS
    pairing_seed: int = 0
    # None plays one chase. Zero plays both starting sides without shaping.
    paired_chase_weight: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_match_settings(self)
        if self.arena_size <= self.start_gap:
            raise ValueError("arena_size must be greater than start_gap")
        weight = self.paired_chase_weight
        if weight is not None and (not math.isfinite(weight) or weight < 0):
            raise ValueError("paired_chase_weight must be finite and non-negative")


@dataclass(frozen=True)
class WalkingPredatorPreyEvaluationResult(EvaluationResult):
    match_score: float
    contact_seconds: float
    contact_fraction: float
    mean_separation: float
    mean_distance_gain: float
    movement_bonus: float
    energy_penalty: float
    build_failed: bool = False
    disqualified: bool = False
    failure_reason: str | None = None


def fitness_callback(config, metrics: dict, opponent_metrics: dict):
    # Half the proximity credit at two meters. This keeps the incentive to
    # close the last meter strong even when a large arena is requested.
    proximity = 1.0 / (1.0 + metrics["mean_separation"] / 2.0)
    pursuit = 0.75 * metrics["contact_fraction"] + 0.25 * proximity
    score = pursuit if metrics["predator"] else 1.0 - pursuit
    # A stationary creature can win against a weak opponent. Give a small
    # advantage to movement that actually improves pursuit or escape.
    movement_bonus = 0.05 * math.tanh(max(0.0, metrics["mean_distance_gain"]))
    energy_penalty = config.energy_weight * metrics["control_energy"]
    fitness = (
        score
        + movement_bonus
        - energy_penalty
        - config.body_count_weight * metrics["body_count"]
        - config.volume_weight
        * excess_volume(metrics["total_volume"], config.volume_penalty_cutoff)
    )
    return make_result(
        WalkingPredatorPreyEvaluationResult,
        fitness,
        dict(
            metrics,
            match_score=score,
            movement_bonus=movement_bonus,
            energy_penalty=energy_penalty,
        ),
    )


def _score_response(mean, normal_dx, reverse_dx, weight):
    # Both roles should travel toward +X in the first chase and -X in
    # the second. Identical displacements cancel. Bound the reward for overshooting.
    bonus = weight * math.tanh((normal_dx - reverse_dx) / 2)
    return replace(
        mean,
        fitness=mean.fitness + bonus,
        movement_bonus=mean.movement_bonus + bonus,
    )


TASK_DEFINITION = TaskDefinition(
    name="walking_predator_prey",
    config_type=WalkingPredatorPreyEvaluationConfig,
    result_type=WalkingPredatorPreyEvaluationResult,
    fitness_callback=fitness_callback,
    rollout_policy=RolloutPolicy(
        contest=True, predator_prey=True, horizontal_origin_distance=True
    ),
    environment=replace(walking_environment("walking_predator_prey"), physics_substeps=4),
    title="Walking predator and prey",
    result_fields=(
        ResultField("Predator match score", "match_score"),
        ResultField("Contact seconds", "contact_seconds"),
        ResultField("Contact fraction", "contact_fraction"),
        ResultField("Mean separation (m)", "mean_separation"),
        ResultField("Predator movement bonus", "movement_bonus"),
        ResultField("Predator energy penalty", "energy_penalty"),
    ),
    order=80,
    allow_eye_evolution=True,
)
