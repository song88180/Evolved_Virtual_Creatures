"""Building blocks of the light-seeking target tasks (swimming_target, walking_target).

A target task puts a light source (the ``light_source`` site) that eye parts
sense (``evc3d.light``) at one target per episode. Each genotype is scored on
``target_episodes`` episodes and the results are averaged (the engine does
this when ``RolloutPolicy.track_target`` is set). Targets come in opposite
pairs ``+r*v`` and ``-r*v`` around the creature's starting center of mass:
``v`` is a random direction (in 3D, or in the horizontal plane for walkers) and
``r`` a random distance from ``target_distance_range``, drawn per pair from
``target_seed``.

Per step the creature closes ``d0 - max(d(t), reach_radius)`` meters, where
``d0`` is the starting distance. Because ``|p - r*v| + |p + r*v| >= 2r`` for any
position ``p``, a creature that ignores its eyes closes at most 0 on each pair,
at every step, so only a creature that uses its eyes can score above 0.

This module holds what the tasks share: the config fields and their rules
(``TargetConfig``, combined with each task's config base), the target layout,
the light placement callback, the stillness penalty (its stall measurement
runs in ``evaluation._TargetTracker``) and the result fields.
Each task module keeps its own fitness expression.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..light import LIGHT_SOURCE_SITE
from .shared import ResultField

DEFAULT_TARGET_EPISODES = 6
DEFAULT_TARGET_DISTANCE_RANGE = (0.3, 2.0)


@dataclass(frozen=True)
class TargetConfig:
    """Config fields of a target task; list it before the task's config base.

    ``class MyTaskConfig(TargetConfig, EvaluationConfig)`` keeps the base's
    fields first and adds these after them (fields the base also has, such as
    ``body_count_weight``, keep their place with the defaults set here).
    """

    # A creature that ignores its eyes scores at most 0, so standing still is
    # the best it can do. With the usual penalties (0.001 per body, energy
    # 1e-6), a single still body then beats every creature that keeps the parts
    # and the movement sensing needs, and evolution never leaves it. These
    # lighter penalties keep that path open.
    body_count_weight: float = 0.0
    closure_weight: float = 1.0
    energy_weight: float = 1e-7
    angular_speed_weight: float = 0.01
    # Standing still would still tie the best a blind creature can do (0), and
    # a creature whose motors mutate away can never come back. So stopping
    # short of the target costs up to still_weight: after stall_grace_seconds
    # (time to get going), every step on which the center of mass moved slower
    # than stall_min_speed over the last stall_window_seconds, before the
    # target is first reached, counts (graded: 1 at a standstill, 0 from
    # stall_min_speed on), and the penalty is still_weight times the share of
    # such steps (stall_fraction). Gentle blind movement escapes it, so
    # evolution keeps moving creatures, whose light-dependent variations it can
    # then select; a creature resting at the light is not penalized.
    # stall_min_speed 0.005 sits near the slowest moving generation-0
    # creatures of both target tasks. It replaced (December 2026) a rule that
    # only charged episodes ending within 0.2 m of the start: creatures learned
    # to travel just that far and stop (most runs plateaued at 0.2 m per 10 s,
    # and successful graph walkers dashed for 2-3 s, then stood still).
    # still_weight or stall_min_speed 0 disables it.
    still_weight: float = 0.05
    stall_min_speed: float = 0.005
    stall_grace_seconds: float = 2.0
    stall_window_seconds: float = 1.0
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
        if (
            self.still_weight < 0.0
            or self.stall_min_speed < 0.0
            or self.stall_grace_seconds < 0.0
        ):
            raise ValueError(
                "still_weight, stall_min_speed and stall_grace_seconds must be non-negative"
            )
        if self.stall_window_seconds <= 0.0:
            raise ValueError("stall_window_seconds must be greater than zero")
        if self.light_response_weight < 0.0:
            raise ValueError("light_response_weight must be non-negative")


def target_offsets(
    seed: int,
    episodes: int,
    distance_range: Sequence[float],
    planar: bool = False,
) -> list[np.ndarray]:
    """Target positions relative to the starting center of mass, in episode order.

    Episodes ``2k`` and ``2k + 1`` are the opposite pair ``+r*v`` and ``-r*v``.
    Directions are uniform over the sphere, or over the horizontal circle when
    ``planar`` (for walkers, which cannot climb to targets above them).
    """
    rng = np.random.default_rng(seed)
    low, high = distance_range
    offsets: list[np.ndarray] = []
    for _ in range(episodes // 2):
        if planar:
            angle = rng.uniform(-math.pi, math.pi)
            direction = np.array((math.cos(angle), math.sin(angle), 0.0))
        else:
            direction = rng.normal(size=3)
            while np.linalg.norm(direction) < 1e-9:
                direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
        distance = rng.uniform(low, high)
        offsets.extend((distance * direction, -distance * direction))
    return offsets


def place_light_source(model, data, config: TargetConfig, planar: bool = False) -> str | None:
    """Environment callback: put the light source at this episode's target.

    Targets are offsets from the creature's current center of mass, so the
    callback runs where the episode starts (after placement, or after settling
    for walkers; see EnvironmentFamily). Use functools.partial for ``planar``.
    """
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
        planar,
    )[config.target_index]
    # A site compiled at the origin is flagged as sharing its body's frame, and
    # MuJoCo then ignores site_pos; clear the flag so the new position is used.
    model.site_sameframe[site_id] = 0
    model.site_pos[site_id] = center + offset
    return None


def stillness_penalty(config: TargetConfig, stall_fraction: float) -> float:
    """Penalty for stopping short of the target: ``still_weight * stall_fraction``.

    ``stall_fraction`` is the episode's share of stalled steps, from 0 to 1,
    measured by ``evaluation._TargetTracker`` (see ``TargetConfig``).
    """
    return config.still_weight * stall_fraction


# Printed by evc3d evaluate after each task's own fields.
TARGET_RESULT_FIELDS = (
    ResultField("Initial target distance", "initial_target_distance"),
    ResultField("Final target distance", "final_target_distance"),
    ResultField("Min target distance", "min_target_distance"),
    ResultField("Mean target closure", "mean_target_closure"),
    ResultField("Time within reach", "time_within_reach_fraction", ".3f"),
    ResultField("Targets reached", "target_reached_fraction", ".3f"),
    ResultField("Stall fraction", "stall_fraction", ".3f"),
    ResultField("Stillness penalty", "stillness_penalty"),
    ResultField("Pair separation", "pair_separation"),
)
