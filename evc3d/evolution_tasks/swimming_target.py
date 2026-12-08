"""Light-seeking swimming task: reach a randomly placed light source and stay there.

The world is the swimming environment plus a light source (the
``light_source`` site) that eye parts sense (``evc3d.light``). Each genotype is
scored on ``target_episodes`` episodes, one per target, and the results are
averaged. Targets come in opposite pairs ``+r*v`` and ``-r*v`` around the
creature's starting center of mass: ``v`` is a random 3D direction and ``r`` a
random distance from ``target_distance_range``, drawn per pair from
``target_seed``.

Per step the creature closes ``d0 - max(d(t), reach_radius)`` meters, where
``d0`` is the starting distance. The fitness is the time average of that,
divided by the largest target distance, minus penalties for control energy,
angular speed and volume (lighter than other swimming tasks; see the config),
and minus a stillness penalty for ending an episode less than
``min_travel_distance`` from where it started. Arriving early and staying at
the target score best, and the episode never ends early. Because
``|p - r*v| + |p + r*v| >= 2r`` for any position ``p``, a creature that ignores
its eyes closes at most 0 on each pair, at every step, so only a creature that
uses its eyes can score above 0.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..light import LIGHT_SOURCE_SITE
from .config import EnvironmentFamily, EvaluationConfig
from .shared import (
    EvaluationResult,
    ResultField,
    RolloutPolicy,
    TaskDefinition,
    excess_volume,
    make_result,
)

DEFAULT_TARGET_EPISODES = 6
DEFAULT_TARGET_DISTANCE_RANGE = (0.3, 2.0)


@dataclass(frozen=True)
class SwimmingTargetEvaluationConfig(EvaluationConfig):
    # A creature that ignores its eyes scores at most 0, so standing still is
    # the best it can do. With the usual swimming penalties (0.001 per body,
    # energy 1e-6), a single still body then beats every creature that keeps
    # the parts and the movement sensing needs, and evolution never leaves it.
    # These lighter penalties keep that path open.
    body_count_weight: float = 0.0
    closure_weight: float = 1.0
    energy_weight: float = 1e-7
    angular_speed_weight: float = 0.01
    # Standing still would still tie the best a blind creature can do (0), and
    # a creature whose motors mutate away can never come back. So an episode
    # that ends within min_travel_distance of its start costs up to
    # still_weight, scaled by how far short it fell. Gentle blind movement
    # costs far less than that, so evolution keeps moving creatures, whose
    # light-dependent variations it can then select. 0 disables it.
    min_travel_distance: float = 0.2
    still_weight: float = 0.05
    # Stepping stone toward steering: reward how far apart the creature ends
    # up in the two episodes of an opposite pair (pair_separation). A creature
    # that ignores its eyes does the same in both, so it earns 0; any
    # light-dependent movement earns some. At 0.25 or less, running away from
    # the light earns nothing net, so only approaching it pays. 0 disables it.
    # 0.10 gave the most successful runs in December 2026 experiments
    # (experiments/target_seeking); 0.25 swam faster but 2 of 8 runs fled.
    light_response_weight: float = 0.10
    target_episodes: int = DEFAULT_TARGET_EPISODES
    target_distance_range: Sequence[float] = DEFAULT_TARGET_DISTANCE_RANGE
    target_seed: int = 0
    target_index: int = 0
    reach_radius: float = 0.1

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "target_distance_range",
            tuple(float(value) for value in self.target_distance_range),
        )
        low_high = self.target_distance_range
        if len(low_high) != 2 or not all(math.isfinite(value) for value in low_high):
            raise ValueError("target_distance_range must be two finite distances")
        if (
            isinstance(self.target_episodes, bool)
            or not isinstance(self.target_episodes, int)
            or self.target_episodes < 2
            or self.target_episodes % 2
        ):
            raise ValueError(
                "target_episodes must be an even integer of at least 2 "
                "(targets come in opposite pairs)"
            )
        if self.reach_radius < 0.0:
            raise ValueError("reach_radius must be non-negative")
        if not self.reach_radius < low_high[0] <= low_high[1]:
            raise ValueError(
                "target_distance_range must satisfy reach_radius < MIN <= MAX"
            )
        if not 0 <= self.target_index < self.target_episodes:
            raise ValueError("target_index must be between 0 and target_episodes - 1")
        if self.min_travel_distance < 0.0 or self.still_weight < 0.0:
            raise ValueError("min_travel_distance and still_weight must be non-negative")
        if self.light_response_weight < 0.0:
            raise ValueError("light_response_weight must be non-negative")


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
    stillness_penalty: float
    pair_separation: float
    build_failed: bool = False
    disqualified: bool = False
    failure_reason: str | None = None


def target_offsets(
    seed: int,
    episodes: int,
    distance_range: Sequence[float],
) -> list[np.ndarray]:
    """Target positions relative to the starting center of mass, in episode order.

    Episodes ``2k`` and ``2k + 1`` are the opposite pair ``+r*v`` and ``-r*v``.
    """
    rng = np.random.default_rng(seed)
    low, high = distance_range
    offsets: list[np.ndarray] = []
    for _ in range(episodes // 2):
        direction = rng.normal(size=3)
        while np.linalg.norm(direction) < 1e-9:
            direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        distance = rng.uniform(low, high)
        offsets.extend((distance * direction, -distance * direction))
    return offsets


def place_light_source(model, data, config: SwimmingTargetEvaluationConfig) -> str | None:
    """Initialization callback: put the light source at this episode's target."""
    import mujoco  # task modules load without MuJoCo; only episodes need it

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, LIGHT_SOURCE_SITE)
    if site_id < 0:
        return "Target task model has no light source."
    body_ids = np.arange(1, model.nbody)
    masses = model.body_mass[body_ids]
    center = (data.xipos[body_ids] * masses[:, None]).sum(axis=0) / masses.sum()
    offset = target_offsets(
        config.target_seed,
        config.target_episodes,
        config.target_distance_range,
    )[config.target_index]
    # A site compiled at the origin is flagged as sharing its body's frame, and
    # MuJoCo then ignores site_pos; clear the flag so the new position is used.
    model.site_sameframe[site_id] = 0
    model.site_pos[site_id] = center + offset
    return None


TASK_ENVIRONMENT = EnvironmentFamily(
    name="swimming_target",
    light_source=True,
    initialization_callback=place_light_source,
)


def stillness_penalty(config: SwimmingTargetEvaluationConfig, travel: float) -> float:
    """Penalty for ending ``travel`` meters from the start (0 from min_travel_distance on)."""
    if config.min_travel_distance <= 0.0:
        return 0.0
    return config.still_weight * max(0.0, 1.0 - travel / config.min_travel_distance)


def fitness_callback(config, metrics: dict, _passive_metrics: dict | None):
    still = stillness_penalty(config, metrics["origin_distance"])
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
    ResultField("Initial target distance", "initial_target_distance"),
    ResultField("Final target distance", "final_target_distance"),
    ResultField("Min target distance", "min_target_distance"),
    ResultField("Mean target closure", "mean_target_closure"),
    ResultField("Time within reach", "time_within_reach_fraction", ".3f"),
    ResultField("Targets reached", "target_reached_fraction", ".3f"),
    ResultField("Stillness penalty", "stillness_penalty"),
    ResultField("Pair separation", "pair_separation"),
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
