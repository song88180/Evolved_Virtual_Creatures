"""Jump as high as possible from a contact floor under Earth gravity."""

from dataclasses import dataclass, replace

from .families import WalkingConfig, walking_environment
from .shared import (
    EvaluationResult,
    ResultField,
    RolloutPolicy,
    TaskDefinition,
    excess_volume,
    make_result,
)

# Resolve short pushes against the floor without changing the controller rate.
TASK_ENVIRONMENT = replace(
    walking_environment("walking_jump"), max_motor_effort=20.0, physics_substeps=4
)


@dataclass(frozen=True)
class WalkingJumpEvaluationConfig(WalkingConfig):
    """Start from rest and score the peak regardless of landing posture."""

    # Require continuous floor contact and low speeds before enabling motors.
    rest_seconds: float = 0.25
    rest_speed: float = 0.01
    joint_rest_speed: float = 0.05
    max_settle_seconds: float = 10.0
    min_center_height_fraction: float = 0.0
    energy_weight: float = 0.0
    angular_speed_weight: float = 0.0
    height_loss_weight: float = 0.0
    body_count_weight: float = 0.0
    volume_weight: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("rest_seconds", "rest_speed", "joint_rest_speed"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be greater than zero")
        if self.max_settle_seconds < max(self.settle_seconds, self.rest_seconds):
            raise ValueError(
                "max_settle_seconds must cover both settle_seconds and rest_seconds"
            )


@dataclass(frozen=True)
class WalkingJumpEvaluationResult(EvaluationResult):
    """Best airborne center-of-mass rise above takeoff, in meters."""

    jump_height: float
    height_loss: float
    build_failed: bool = False
    disqualified: bool = False
    failure_reason: str | None = None


def fitness_callback(config, metrics: dict, _passive_metrics: dict | None):
    fitness = (
        metrics["jump_height"]
        - config.energy_weight * metrics["control_energy"]
        - config.angular_speed_weight * metrics["mean_angular_speed"]
        - config.height_loss_weight * metrics["height_loss"]
        - config.body_count_weight * metrics["body_count"]
        - config.volume_weight
        * excess_volume(metrics["total_volume"], config.volume_penalty_cutoff)
    )
    return make_result(WalkingJumpEvaluationResult, fitness, metrics)


TASK_DEFINITION = TaskDefinition(
    name="walking_jump",
    config_type=WalkingJumpEvaluationConfig,
    result_type=WalkingJumpEvaluationResult,
    fitness_callback=fitness_callback,
    rollout_policy=RolloutPolicy(track_jump_height=True, horizontal_origin_distance=True),
    environment=TASK_ENVIRONMENT,
    title="Vertical jump walking_jump evaluation",
    result_fields=(
        ResultField("Jump height (m)", "jump_height"),
        ResultField("Height loss", "height_loss"),
    ),
    order=42,
)
