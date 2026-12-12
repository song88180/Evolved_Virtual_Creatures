"""Light-seeking swimming task: reach a randomly placed light source and stay there.

The world is the swimming environment plus a light source that eye parts sense.
Targets are opposite pairs in 3D around the creature's starting center of mass
(see ``evolution_tasks.targets`` for the layout, the shared config fields and
why a creature that ignores its eyes cannot score above 0).

The fitness is the time-averaged closure divided by the largest target
distance, plus ``light_response_weight`` times the pair separation (also
divided by it), minus penalties for control energy, angular speed and volume
(lighter than other swimming tasks), and minus a stillness penalty for
stopping short of the target (``stall_fraction``, see ``TargetConfig``).
Arriving early and staying at the target score best; the episode never ends
early.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import EnvironmentFamily, EvaluationConfig
from .shared import (
    EvaluationResult,
    ResultField,
    RolloutPolicy,
    TaskDefinition,
    excess_volume,
    make_result,
)
from .targets import (  # noqa: F401  (target_offsets: re-exported for callers)
    DEFAULT_TARGET_DISTANCE_RANGE,
    DEFAULT_TARGET_EPISODES,
    TARGET_RESULT_FIELDS as _TARGET_FIELDS,
    TargetConfig,
    place_light_source,
    stillness_penalty,
    target_offsets,
)


@dataclass(frozen=True)
class SwimmingTargetEvaluationConfig(TargetConfig, EvaluationConfig):
    """Swimming settings plus the target fields of ``TargetConfig``."""


@dataclass(frozen=True)
class SwimmingTargetEvaluationResult(EvaluationResult):
    """Result of the light-seeking swimming task (averaged over its targets)."""

    vertical_drift_speed: float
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


TASK_ENVIRONMENT = EnvironmentFamily(
    name="swimming_target",
    light_source=True,
    initialization_callback=place_light_source,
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
        - config.body_count_weight * metrics["body_count"]
        - config.volume_weight
        * excess_volume(metrics["total_volume"], config.volume_penalty_cutoff)
        - still
    )
    return make_result(
        SwimmingTargetEvaluationResult,
        fitness,
        dict(metrics, stillness_penalty=still, pair_separation=separation),
    )


TARGET_RESULT_FIELDS = (
    ResultField("Vertical drift speed", "vertical_drift_speed"),
    *_TARGET_FIELDS,
)


TASK_DEFINITION = TaskDefinition(
    name="swimming_target",
    config_type=SwimmingTargetEvaluationConfig,
    result_type=SwimmingTargetEvaluationResult,
    fitness_callback=fitness_callback,
    rollout_policy=RolloutPolicy(track_target=True),
    environment=TASK_ENVIRONMENT,
    title="Light-seeking swimming_target evaluation",
    result_fields=TARGET_RESULT_FIELDS,
    order=25,
    allow_eye_evolution=True,
)
