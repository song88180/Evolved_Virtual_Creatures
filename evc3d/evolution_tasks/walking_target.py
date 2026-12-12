"""Light-seeking walking task: walk to a randomly placed light source and stay there.

The walking world (gravity and a contact floor) plus a light source that eye
parts sense. A walker cannot climb, so targets are opposite pairs on a
horizontal ring at the creature's height, placed once it has settled onto the
floor (``settled_callback``), and distances are measured along the floor with
height ignored. ``evolution_tasks.targets`` has the shared layout, config
fields and why a creature that ignores its eyes cannot score above 0.

The fitness is the time-averaged closure divided by the largest target
distance, plus ``light_response_weight`` times the pair separation (also
divided by it), minus penalties for control energy, angular speed, height loss
and volume, and minus a stillness penalty for stopping short of the target
(``stall_fraction``, measured along the floor; see ``TargetConfig``). Graph
walkers often dashed for a few seconds and then stood still; this penalty
pushes them to keep going. The usual walking start rules
apply, and a creature whose center of mass drops below half its start height
is disqualified.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

from .families import WalkingConfig, walking_environment
from .shared import (
    WALKING_RESULT_FIELDS,
    EvaluationResult,
    RolloutPolicy,
    TaskDefinition,
    excess_volume,
    make_result,
)
from .targets import (
    TARGET_RESULT_FIELDS,
    TargetConfig,
    place_light_source,
    stillness_penalty,
)


@dataclass(frozen=True)
class WalkingTargetEvaluationConfig(TargetConfig, WalkingConfig):
    """Walking settings plus the target fields of ``TargetConfig``."""


@dataclass(frozen=True)
class WalkingTargetEvaluationResult(EvaluationResult):
    """Result of the light-seeking walking task (averaged over its targets)."""

    height_loss: float
    mean_upright_error: float
    initial_target_distance: float
    final_target_distance: float
    min_target_distance: float
    mean_target_closure: float
    time_within_reach_fraction: float
    target_reached_fraction: float
    stall_fraction: float
    stillness_penalty: float
    pair_separation: float
    build_failed: bool = False
    disqualified: bool = False
    failure_reason: str | None = None


TASK_ENVIRONMENT = replace(
    walking_environment("walking_target"),
    light_source=True,
    settled_callback=partial(place_light_source, planar=True),
)


def fitness_callback(config, metrics: dict, _passive_metrics: dict | None):
    still = stillness_penalty(config, metrics["stall_fraction"])
    # Reported by evaluate_task, which compares the two episodes of each pair.
    separation = metrics.get("pair_separation", 0.0)
    fitness = (
        config.closure_weight
        * metrics["mean_target_closure"]
        / config.target_distance_range[1]
        + config.light_response_weight * separation / config.target_distance_range[1]
        - config.energy_weight * metrics["control_energy"]
        - config.angular_speed_weight * metrics["mean_angular_speed"]
        - config.height_loss_weight * metrics["height_loss"]
        - config.body_count_weight * metrics["body_count"]
        - config.volume_weight
        * excess_volume(metrics["total_volume"], config.volume_penalty_cutoff)
        - still
    )
    return make_result(
        WalkingTargetEvaluationResult,
        fitness,
        dict(metrics, stillness_penalty=still, pair_separation=separation),
    )


TASK_DEFINITION = TaskDefinition(
    name="walking_target",
    config_type=WalkingTargetEvaluationConfig,
    result_type=WalkingTargetEvaluationResult,
    fitness_callback=fitness_callback,
    rollout_policy=RolloutPolicy(
        track_target=True, track_root_upright=True, horizontal_origin_distance=True
    ),
    environment=TASK_ENVIRONMENT,
    title="Light-seeking walking_target evaluation",
    result_fields=(*WALKING_RESULT_FIELDS, *TARGET_RESULT_FIELDS),
    order=45,
    allow_eye_evolution=True,
)
