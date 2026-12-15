"""Score a genotype on a task.

``evaluate_task`` builds the creature, enforces the task's scoring rules
(volume limits, start rules, collision disqualification), runs the metric
rollout, and returns the task's typed result. Shared mechanics (placement,
settling, safety checks) live in ``evc3d.simulation``; task loading lives in
``evc3d.evolution_tasks``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import fields, replace
from typing import Sequence

import mujoco
import numpy as np

from .control import (
    actuator_ids_for_controllers,
    apply_controller,
    create_brain_runtime,
)
from .evolution_tasks import config as task_config
from .evolution_tasks import shared as task_shared
from .genotype import Genotype
from .graph_analysis import PhenotypeBuildAbort
from .light import LIGHT_SOURCE_SITE
from .phenotype import PhenotypeBuilder
from .simulation import (
    copy_simulation_state,
    creature_height,
    has_floor_contact,
    has_floor_penetration,
    has_nonparent_self_collision,
    mesh_hull_volume,
    simulation_failure_reason,
    start_episode,
)


INITIAL_FLOOR_OVERLAP_REASON = "Creature overlaps the floor at initialization."
MINIMUM_BODY_VOLUME_REASON = "Creature body volume is below the minimum allowed volume."
MINIMUM_TOTAL_VOLUME_REASON = (
    "Creature total volume is below the minimum allowed volume."
)
WALKING_CENTER_HEIGHT_DROP_REASON = (
    "Creature center of mass dropped below the walking height threshold."
)
MAXIMUM_CREATURE_HEIGHT_REASON = "Creature height exceeds the maximum allowed height."
DEFAULT_UPRIGHT_ERROR_WEIGHT = task_config.DEFAULT_UPRIGHT_ERROR_WEIGHT


def evaluate_task(
    genotype: Genotype,
    definition: task_shared.TaskDefinition,
    config: task_config.EvaluationConfig | None = None,
    environment: task_config.EnvironmentFamily | None = None,
):
    """Build, simulate, and score a genotype using its registered task callbacks.

    ``config`` and ``environment`` override the definition's own values for
    this call only; ``definition`` itself (often a shared registry object) is
    never modified. A task with ``RolloutPolicy.track_target`` runs one
    episode per target (``config.target_episodes``) and averages the results.
    """
    overrides = {}
    if config is not None:
        overrides["config"] = config
    if environment is not None:
        overrides["environment"] = environment
    if overrides:
        definition = replace(definition, **overrides)
    config = definition.config
    if not isinstance(config, definition.config_type):
        raise TypeError(
            f"Task {definition.name!r} requires {definition.config_type.__name__}, "
            f"not {type(config).__name__}"
        )
    if definition.is_contest:
        raise ValueError(
            f"Task {definition.name!r} scores creatures against each other; "
            "use evc3d.match.evaluate_match or evc3d.competition."
        )

    def failed(reason: str):
        return definition.failed_task_callback(config, reason)

    built = _build_model(genotype, definition)
    if isinstance(built, str):
        return failed(built)
    model, data, builder = built
    if not definition.rollout_policy.track_target:
        return _score_episode(model, data, builder, definition, config)

    # One episode per target, each from a fresh state; any failure fails all.
    # All episodes run before any is scored, so each can be compared with the
    # episode of the opposite target (episodes 2k and 2k + 1 are a pair).
    episodes = []
    for target_index in range(config.target_episodes):
        episode_config = replace(config, target_index=target_index)
        measured = _episode_metrics(
            model, mujoco.MjData(model), builder, definition, episode_config
        )
        if isinstance(measured, str):
            return definition.failed_task_callback(episode_config, measured)
        episodes.append((episode_config, *measured))
    for first, second in zip(episodes[::2], episodes[1::2]):
        separation = float(
            np.linalg.norm(
                np.asarray(first[1]["displacement"]) - np.asarray(second[1]["displacement"])
            )
        )
        first[1]["pair_separation"] = second[1]["pair_separation"] = separation
    results = []
    for episode_config, controlled, passive in episodes:
        result = _scored_result(definition, episode_config, controlled, passive)
        if result.build_failed or result.disqualified:
            return result
        results.append(result)
    return average_results(results)


def check_buildable(
    genotype: Genotype,
    definition: task_shared.TaskDefinition,
) -> tuple[int, float] | str:
    """Build ``genotype`` alone and apply the task's volume limits.

    Returns ``(body_count, total_volume)``, or the failure reason. Contests
    use this to reject unbuildable creatures before pairing them.
    """
    built = _build_model(genotype, definition)
    if isinstance(built, str):
        return built
    model = built[0]
    return max(model.nbody - 1, 0), _creature_volume(model)


def _score_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    builder: PhenotypeBuilder,
    definition: task_shared.TaskDefinition,
    config: task_config.EvaluationConfig,
):
    """Start, simulate, and score one episode; return the task's result."""
    measured = _episode_metrics(model, data, builder, definition, config)
    if isinstance(measured, str):
        return definition.failed_task_callback(config, measured)
    return _scored_result(definition, config, *measured)


def _scored_result(definition, config, controlled_metrics, passive_metrics):
    """Apply the task's fitness callback to one episode's metrics."""
    result = definition.fitness_callback(config, controlled_metrics, passive_metrics)
    if not math.isfinite(result.fitness):
        return definition.failed_task_callback(
            config, "Simulation produced a non-finite fitness."
        )
    return result


def _episode_metrics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    builder: PhenotypeBuilder,
    definition: task_shared.TaskDefinition,
    config: task_config.EvaluationConfig,
):
    """Start and simulate one episode.

    Returns ``(controlled_metrics, passive_metrics)`` (``passive_metrics`` is
    None without a passive baseline), or a failure reason string.
    """

    def failed(reason: str):
        return reason

    environment = definition.environment
    # Scored start: place, enforce the start rules, and settle. Viewing calls
    # start_episode without start_check, so both start from the same state.
    failure = start_episode(
        model, data, config, environment, start_check=start_rule_failure
    )
    if failure is not None:
        return failed(failure)

    policy = definition.rollout_policy
    initial_state = data
    if policy.passive_baseline:
        initial_state = copy_simulation_state(model, data)
    controlled_metrics = _run_episode(
        model,
        initial_state,
        builder,
        config,
        policy,
        root_body_name=(builder.root_body_name if policy.track_root_upright else None),
        physics_substeps=environment.physics_substeps,
    )
    if isinstance(controlled_metrics, str):
        return failed(controlled_metrics)

    passive_metrics = None
    if policy.passive_baseline:
        passive_metrics = _run_episode(
            model,
            copy_simulation_state(model, data),
            builder,
            config,
            policy,
            apply_controls=False,
            physics_substeps=environment.physics_substeps,
        )
        if isinstance(passive_metrics, str):
            return failed(passive_metrics)
    return controlled_metrics, passive_metrics


def average_results(results: list):
    """Average per-target results into one result of the same type.

    Fitness and float metrics are averaged (an optional metric over the
    episodes that report it); counts, flags, and text are taken from the first
    episode, since they do not change between targets.
    """
    values = {}
    for item in fields(results[0]):
        episode_values = [getattr(result, item.name) for result in results]
        reported = [value for value in episode_values if value is not None]
        if not reported:
            values[item.name] = None
        elif all(
            isinstance(value, float) and not isinstance(value, bool)
            for value in reported
        ):
            values[item.name] = sum(reported) / len(reported)
        else:
            values[item.name] = episode_values[0]
    return type(results[0])(**values)


def start_rule_failure(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: task_config.EvaluationConfig,
) -> str | None:
    """Check the task's rules for a valid start (floor contact, creature height).

    Read-only: inspects the placed state without modifying it.
    """
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    contact_policy = config.initial_floor_contact_policy
    if contact_policy == "allow" or floor_id < 0:
        violates_floor_rule = False
    elif contact_policy == "no_penetration":
        violates_floor_rule = has_floor_penetration(model, data, floor_id)
    elif contact_policy == "no_contact":
        violates_floor_rule = has_floor_contact(model, data, floor_id)
    else:
        # Configs reject unknown policies, but never let one score as "allow".
        raise ValueError(f"Unknown initial floor contact policy: {contact_policy!r}")
    if violates_floor_rule:
        return INITIAL_FLOOR_OVERLAP_REASON
    return _walking_height_failure_reason(model, data, config)


def _walking_height_failure_reason(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: task_config.EvaluationConfig,
) -> str | None:
    max_height = config.max_creature_height
    if max_height <= 0.0:
        return None
    height = creature_height(model, data)
    if height <= max_height:
        return None
    return (
        f"{MAXIMUM_CREATURE_HEIGHT_REASON} Creature height is "
        f"{height:.6f} m; maximum is {max_height:.6f} m."
    )


def _build_model(
    genotype: Genotype,
    definition: task_shared.TaskDefinition,
):
    config = definition.config
    try:
        builder = PhenotypeBuilder(genotype, definition)
        mjcf = builder.build()
    except PhenotypeBuildAbort as error:
        return str(error)
    try:
        model = mujoco.MjModel.from_xml_string(mjcf)
    except ValueError as error:
        return str(error)
    volume_failure = _creature_volume_failure_reason(model, config)
    if volume_failure is not None:
        return volume_failure
    total_volume = _creature_volume(model)
    if total_volume > config.max_volume:
        return (
            f"Creature volume {total_volume:.6f} m^3 exceeds maximum "
            f"allowed volume {config.max_volume:.6f} m^3."
        )
    return model, mujoco.MjData(model), builder


class _FloorContactTracker:
    """Watch for the first floor contact and where the creature was then.

    A task that tracks floor contact measures distance and speed up to the
    first touch, so the tracker records both the time and the center of mass.
    """

    def __init__(self, model, data, initial_center_of_mass: np.ndarray):
        self.floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.first_contact_time: float | None = None
        self.contact_position: np.ndarray | None = None
        if self.floor_id >= 0 and has_floor_contact(model, data, self.floor_id):
            self.first_contact_time = 0.0
            self.contact_position = initial_center_of_mass.copy()

    def update(self, model, data) -> None:
        if (
            self.floor_id >= 0
            and self.first_contact_time is None
            and has_floor_contact(model, data, self.floor_id)
        ):
            self.first_contact_time = float(data.time)
            self.contact_position = _creature_center_of_mass(model, data)


class _JumpHeightTracker:
    """Measure each jump from the last grounded sample to its airborne peak."""

    def __init__(self, model, data):
        self.floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.takeoff_height: float | None = None
        self.jump_height = 0.0
        self.update(model, data)

    def update(self, model, data) -> None:
        # In a single-creature rollout the world subtree contains only the
        # creature's mass. MuJoCo already computes its center at every step.
        height = float(data.subtree_com[0, 2])
        if self.floor_id >= 0 and has_floor_contact(model, data, self.floor_id):
            self.takeoff_height = height
        elif self.takeoff_height is not None:
            self.jump_height = max(self.jump_height, height - self.takeoff_height)


class _TargetTracker:
    """Track the center of mass's distance to the target (``light_source``).

    Per step the creature has closed ``d0 - max(d, reach_radius)`` meters,
    where ``d0`` is the starting distance; the mean of that is
    ``mean_target_closure``. Inside ``reach_radius`` counts as at the target.

    ``stall_fraction`` measures stopping short of the target: from
    ``max(stall_grace_seconds, stall_window_seconds)`` on, each step adds
    ``max(0, 1 - v / stall_min_speed)``, where ``v`` is the center of mass's
    net speed over the last ``stall_window_seconds``, until the target is first
    reached (steps after that add 0); the sum is divided by the steps counted.
    A creature that never moves scores 1, one that keeps moving or rests at the
    target scores 0. ``stall_min_speed`` 0 turns it off (always 0).
    """

    def __init__(
        self,
        model,
        data,
        initial_center_of_mass,
        reach_radius: float,
        horizontal: bool = False,
        stall_min_speed: float = 0.0,
        stall_grace_seconds: float = 0.0,
        stall_window_seconds: float = 1.0,
    ):
        self.site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, LIGHT_SOURCE_SITE
        )
        if self.site_id < 0:
            raise ValueError("The task tracks a target but the model has no light source.")
        self.reach_radius = reach_radius
        # Walkers are scored on distance along the floor, height ignored.
        self.horizontal = horizontal
        self.initial_distance = self._distance(data, initial_center_of_mass)
        self.distance = self.initial_distance
        self.min_distance = self.initial_distance
        self.closure_sum = 0.0
        self.within_reach_count = 0
        self.sample_count = 0
        self.stall_min_speed = stall_min_speed
        self.stall_start = max(stall_grace_seconds, stall_window_seconds)
        self.stall_window = stall_window_seconds
        # (time, position) samples covering the last stall_window seconds.
        self.recent = deque([(float(data.time), self._position(initial_center_of_mass))])
        self.stall_sum = 0.0
        self.stall_count = 0

    def _position(self, center_of_mass: np.ndarray) -> np.ndarray:
        return np.array(center_of_mass[:2] if self.horizontal else center_of_mass)

    def _distance(self, data, center_of_mass: np.ndarray) -> float:
        offset = data.site_xpos[self.site_id] - center_of_mass
        if self.horizontal:
            offset = offset[:2]
        return float(np.linalg.norm(offset))

    def update(self, data, center_of_mass: np.ndarray) -> None:
        distance = self._distance(data, center_of_mass)
        self.distance = distance
        self.min_distance = min(self.min_distance, distance)
        self.closure_sum += self.initial_distance - max(distance, self.reach_radius)
        self.within_reach_count += distance <= self.reach_radius
        self.sample_count += 1
        if self.stall_min_speed > 0.0:
            self._update_stall(float(data.time), self._position(center_of_mass))

    def _update_stall(self, time: float, position: np.ndarray) -> None:
        recent = self.recent
        recent.append((time, position))
        # Keep the newest sample that is at least one window old as the start.
        while len(recent) > 2 and time - recent[1][0] >= self.stall_window - 1e-9:
            recent.popleft()
        if time < self.stall_start - 1e-9:
            return
        self.stall_count += 1
        if self.min_distance <= self.reach_radius:
            return
        start_time, start_position = recent[0]
        speed = float(np.linalg.norm(position - start_position)) / max(
            time - start_time, 1e-12
        )
        self.stall_sum += max(0.0, 1.0 - speed / self.stall_min_speed)

    def metrics(self) -> dict:
        samples = max(self.sample_count, 1)
        return {
            "initial_target_distance": self.initial_distance,
            "final_target_distance": self.distance,
            "min_target_distance": self.min_distance,
            "mean_target_closure": self.closure_sum / samples,
            "time_within_reach_fraction": self.within_reach_count / samples,
            "target_reached_fraction": (
                1.0 if self.min_distance <= self.reach_radius else 0.0
            ),
            "stall_fraction": self.stall_sum / max(self.stall_count, 1),
        }


class _UprightTracker:
    """Accumulate how far the root body's up axis tilts from vertical."""

    def __init__(self, body_id: int):
        self.body_id = body_id
        self.error_sum = 0.0

    @classmethod
    def for_body(cls, model, body_name: str | None) -> "_UprightTracker | None":
        if body_name is None:
            return None
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        return cls(body_id) if body_id >= 0 else None

    def update(self, data) -> None:
        self.error_sum += max(0.0, 1.0 - float(data.xmat[self.body_id, 8]))


def _run_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    builder: PhenotypeBuilder,
    config: task_config.EvaluationConfig,
    policy: task_shared.RolloutPolicy = task_shared.RolloutPolicy(),
    root_body_name: str | None = None,
    apply_controls: bool = True,
    physics_substeps: int = 1,
):
    """Simulate one episode and return its metrics, or a failure reason string.

    Controllers update every ``physics_substeps`` MuJoCo steps (one control
    step; see ``EnvironmentFamily.physics_substeps``).

    The metrics cover everything the rollout can measure (distances, speeds,
    energy, drift, height loss, jump height, first floor contact); each task's result type
    keeps the fields it declares. ``mean_upright_error`` is reported only when
    ``root_body_name`` is given. Disqualifications (self-collision, instability,
    a walking creature dropping too low) return a reason string instead.
    """
    actuator_ids = actuator_ids_for_controllers(model, builder.actuator_controllers)
    # Neuron state starts fresh for every episode, including the passive one.
    brain = (
        create_brain_runtime(
            model,
            builder.brain_spec,
            physics_substeps,
            builder.actuator_controllers,
            builder.eyes,
        )
        if apply_controls
        else None
    )
    target_direction = _normalized_target_direction(config.target_direction)
    mujoco.mj_forward(model, data)
    initial_center_of_mass = _creature_center_of_mass(model, data)
    floor = (
        _FloorContactTracker(model, data, initial_center_of_mass)
        if policy.track_floor_contact
        else None
    )
    upright = _UprightTracker.for_body(model, root_body_name)
    jump = _JumpHeightTracker(model, data) if policy.track_jump_height else None
    target = (
        _TargetTracker(
            model,
            data,
            initial_center_of_mass,
            config.reach_radius,
            horizontal=policy.horizontal_origin_distance,
            stall_min_speed=config.stall_min_speed,
            stall_grace_seconds=config.stall_grace_seconds,
            stall_window_seconds=config.stall_window_seconds,
        )
        if policy.track_target
        else None
    )
    previous_time = data.time
    control_energy = 0.0
    actuator_gear_norms = np.linalg.norm(
        model.actuator_gear[actuator_ids],
        axis=1,
    )
    angular_speed_sum = 0.0
    sample_count = 0

    max_steps = max(1, math.ceil(config.episode_seconds / model.opt.timestep))
    for step in range(max_steps):
        if data.time >= config.episode_seconds:
            break
        if step % physics_substeps == 0:
            # Controllers update once per control step, whatever the substeps.
            if apply_controls:
                apply_controller(model, data, builder.actuator_controllers, brain)
            else:
                data.ctrl[actuator_ids] = 0.0
        ctrl = data.ctrl.copy()
        mujoco.mj_step(model, data)
        if (
            config.disallow_collision
            and has_nonparent_self_collision(model, data)
        ):
            return task_shared.DISALLOWED_COLLISION_REASON
        if floor is not None:
            floor.update(model, data)
        if jump is not None:
            jump.update(model, data)
        failure = simulation_failure_reason(data, previous_time, config)
        if failure is not None:
            return failure

        dt = data.time - previous_time
        previous_time = data.time
        control_effort = ctrl[actuator_ids] * actuator_gear_norms
        control_energy += float(dt * (control_effort @ control_effort))
        if model.nv >= 6:
            angular_speed_sum += float(np.linalg.norm(data.qvel[3:6]))
        if upright is not None:
            upright.update(data)
        if target is not None:
            target.update(data, _creature_center_of_mass(model, data))
        sample_count += 1

    if jump is not None:
        # mj_step can leave contacts and derived positions one step behind.
        # Include a peak reached on the final integration step.
        mujoco.mj_forward(model, data)
        jump.update(model, data)
    final_center_of_mass = _creature_center_of_mass(model, data)
    first_contact_time = floor.first_contact_time if floor is not None else None
    measured_position = final_center_of_mass
    if floor is not None and floor.contact_position is not None:
        measured_position = floor.contact_position
    simulated_seconds = max(float(data.time), model.opt.timestep)
    # Distance and speed are measured up to the first floor contact, if any.
    measurement_seconds = simulated_seconds
    if first_contact_time is not None:
        measurement_seconds = max(first_contact_time, model.opt.timestep)

    metrics = _travel_metrics(
        measured_position - initial_center_of_mass,
        target_direction,
        measurement_seconds,
        horizontal_only=policy.horizontal_origin_distance,
    )
    metrics.update(
        control_energy=control_energy,
        mean_angular_speed=angular_speed_sum / max(sample_count, 1),
        simulated_seconds=simulated_seconds,
        actuator_count=len(actuator_ids),
        body_count=max(model.nbody - 1, 0),
        total_volume=_creature_volume(model),
        height_loss=max(
            0.0, float(initial_center_of_mass[2] - final_center_of_mass[2])
        ),
        vertical_drift_speed=abs(
            float(final_center_of_mass[2] - initial_center_of_mass[2])
        )
        / simulated_seconds,
        first_ground_contact_time=first_contact_time,
    )
    if jump is not None:
        metrics["jump_height"] = jump.jump_height
    if target is not None:
        metrics.update(target.metrics())
        # Final center-of-mass displacement, so evaluate_task can compare the
        # episodes of opposite targets (see pair_separation).
        displacement = final_center_of_mass - initial_center_of_mass
        if policy.horizontal_origin_distance:
            displacement[2] = 0.0
        metrics["displacement"] = tuple(float(value) for value in displacement)
    if upright is not None:
        min_center_height = (
            initial_center_of_mass[2] * config.min_center_height_fraction
        )
        if final_center_of_mass[2] < min_center_height:
            return WALKING_CENTER_HEIGHT_DROP_REASON
        metrics["mean_upright_error"] = upright.error_sum / max(sample_count, 1)
    return metrics


def _travel_metrics(
    displacement: np.ndarray,
    target_direction: Sequence[float],
    measurement_seconds: float,
    horizontal_only: bool,
) -> dict:
    """Distances and speeds of a center-of-mass displacement.

    ``horizontal_only`` ignores the vertical component, for tasks that reward
    ground travel and score height separately.
    """
    if horizontal_only:
        displacement = displacement.copy()
        displacement[2] = 0.0
    forward_distance = float(displacement @ target_direction)
    origin_distance = float(np.linalg.norm(displacement))
    lateral = displacement - forward_distance * np.asarray(target_direction)
    return {
        "origin_distance": origin_distance,
        "average_origin_speed": origin_distance / measurement_seconds,
        "forward_distance": forward_distance,
        "average_forward_speed": forward_distance / measurement_seconds,
        "sideways_drift_speed": abs(float(lateral[1])) / measurement_seconds,
    }


def _normalized_target_direction(target_direction: Sequence[float]):
    if len(target_direction) != 3:
        raise ValueError("target_direction must have three components")
    norm = math.sqrt(sum(component * component for component in target_direction))
    if norm == 0.0:
        raise ValueError("target_direction must be non-zero")
    return tuple(component / norm for component in target_direction)


def _creature_center_of_mass(
    model: mujoco.MjModel, data: mujoco.MjData
) -> np.ndarray:
    body_ids = np.arange(1, model.nbody)
    masses = model.body_mass[body_ids]
    total_mass = float(np.sum(masses))
    if total_mass <= 0.0:
        return data.qpos[:3].copy()
    return (data.xipos[body_ids] * masses[:, None]).sum(axis=0) / total_mass


def _creature_volume(model: mujoco.MjModel) -> float:
    return sum(_creature_body_volumes(model).values())


def _creature_body_volumes(model: mujoco.MjModel) -> dict[int, float]:
    body_volumes = {body_id: 0.0 for body_id in range(1, model.nbody)}
    if not body_volumes:
        return body_volumes

    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        if body_id == 0:
            continue
        geom_type = model.geom_type[geom_id]
        size = model.geom_size[geom_id]
        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            volume = 8.0 * float(np.prod(size[:3]))
        elif geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            volume = 4.0 / 3.0 * math.pi * float(np.prod(size[:3]))
        elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            volume = 4.0 / 3.0 * math.pi * float(size[0]) ** 3
        elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            radius = float(size[0])
            half_length = float(size[1])
            volume = (
                2.0 * math.pi * radius * radius * half_length
                + 4.0 / 3.0 * math.pi * radius ** 3
            )
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius = float(size[0])
            half_length = float(size[1])
            volume = 2.0 * math.pi * radius * radius * half_length
        elif geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            volume = mesh_hull_volume(model, int(model.geom_dataid[geom_id]))
        else:
            continue
        body_volumes[body_id] += volume
    return body_volumes


def _creature_volume_failure_reason(
    model: mujoco.MjModel,
    config: task_config.EvaluationConfig,
) -> str | None:
    min_body_volume = config.min_body_volume
    body_volumes = _creature_body_volumes(model)
    if min_body_volume > 0.0:
        for body_id, body_volume in body_volumes.items():
            if body_volume >= min_body_volume:
                continue
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if body_name is None:
                body_name = f"body {body_id}"
            return (
                f"{MINIMUM_BODY_VOLUME_REASON} {body_name!r} has volume "
                f"{body_volume:.6g} m^3; minimum is {min_body_volume:.6g} m^3."
            )

    min_total_volume = config.min_total_volume
    total_volume = sum(body_volumes.values())
    if total_volume < min_total_volume:
        return (
            f"{MINIMUM_TOTAL_VOLUME_REASON} Creature has volume "
            f"{total_volume:.6g} m^3; minimum is {min_total_volume:.6g} m^3."
        )
    return None
