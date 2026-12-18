"""Simulation mechanics shared by scoring and viewing.

Placing and settling a creature at the episode start, copying simulation
state, floor and height geometry, and the physics safety checks (numerical
instability and non-parent self-collision). ``evc3d.evaluation`` adds the
scoring rules and metrics on top; ``evc3d.scene`` uses these directly for the
viewer and MP4 recording, so all of them start and step identically.
"""

from __future__ import annotations

import math
from typing import Callable

import mujoco
import numpy as np

from .evolution_tasks.config import EnvironmentFamily, EvaluationConfig
from .evolution_tasks.shared import DISALLOWED_COLLISION_REASON

NUMERICAL_INSTABILITY_REASON = "Simulation became numerically unstable."
# When a creature that need not rest (``require_rest`` false) is still moving
# at ``max_settle_seconds``, settling continues for at most this long with
# velocities decaying at this rate (1/s), so a rocker slides into the bottom
# of its swing instead of being frozen partway up it with energy to spare.
DAMPED_RELAX_SECONDS = 5.0
DAMPED_RELAX_RATE = 4.0


def start_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: EvaluationConfig,
    environment: EnvironmentFamily,
    start_check: Callable[[mujoco.MjModel, mujoco.MjData, EvaluationConfig], str | None] | None = None,
) -> str | None:
    """Prepare the episode start; return a failure reason, or None.

    Places the creature (``place_creature``), runs ``start_check`` on the placed
    state if given, settles (``settle_model``), runs the environment's
    ``settled_callback`` if any, and resets time to zero.
    Scoring passes its start rules as ``start_check``; viewing passes none, so
    any buildable creature starts from the same state the scored episode does.
    ``start_check`` must only read the state.
    """
    failure = place_creature(model, data, config, environment)
    if failure is not None:
        return failure
    if start_check is not None:
        failure = start_check(model, data, config)
        if failure is not None:
            return failure
    failure = settle_model(model, data, config)
    if failure is not None:
        return failure
    callback = environment.settled_callback
    if callback is not None:
        # Positions derived from the state (body frames, centers of mass) lag
        # one step behind after mj_step; bring them up to date first.
        mujoco.mj_forward(model, data)
        failure = callback(model, data, config)
        if failure is not None:
            return failure
        mujoco.mj_forward(model, data)
    data.time = 0.0
    return None


def copy_simulation_state(
    model: mujoco.MjModel, source: mujoco.MjData
) -> mujoco.MjData:
    """Copy the dynamic MuJoCo state for an independent rollout."""
    copied = mujoco.MjData(model)
    copied.time = source.time
    copied.qpos[:] = source.qpos
    copied.qvel[:] = source.qvel
    copied.ctrl[:] = source.ctrl
    if copied.act.size:
        copied.act[:] = source.act
    if copied.mocap_pos.size:
        copied.mocap_pos[:] = source.mocap_pos
    if copied.mocap_quat.size:
        copied.mocap_quat[:] = source.mocap_quat
    mujoco.mj_forward(model, copied)
    return copied


def creature_geom_ids(
    model: mujoco.MjModel, root_body_id: int | None = None
) -> list[int]:
    """Geoms of one creature (the tree under ``root_body_id``), or of every body."""
    return [
        geom_id
        for geom_id in range(model.ngeom)
        if model.geom_bodyid[geom_id] != 0
        and (
            root_body_id is None
            or model.body_rootid[model.geom_bodyid[geom_id]] == root_body_id
        )
    ]


def root_free_joint(model: mujoco.MjModel, root_body_id: int | None = None) -> int | None:
    """Id of a creature's free root joint (the first one when no root is given)."""
    for joint_id in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
        if root_body_id is None or model.jnt_bodyid[joint_id] == root_body_id:
            return int(joint_id)
    return None


def lift_to_floor_clearance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    floor_id: int,
    clearance: float,
    root_body_id: int | None = None,
) -> str | None:
    """Raise a creature until its lowest point is ``clearance`` above the floor.

    Only raises, never lowers. Returns a failure reason, or None. Without
    ``root_body_id`` the first free joint and every creature geom are used.
    """
    joint_id = root_free_joint(model, root_body_id)
    if joint_id is None:
        return "creature has no free root joint."
    qpos_adr = int(model.jnt_qposadr[joint_id])
    lowest_z = min(
        _geom_lowest_world_z(model, data, geom_id)
        for geom_id in creature_geom_ids(model, root_body_id)
    )
    required_shift = float(data.geom_xpos[floor_id, 2]) + clearance - lowest_z
    if required_shift > 0.0:
        data.qpos[qpos_adr + 2] += required_shift
    mujoco.mj_forward(model, data)
    return None


def place_creature(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: EvaluationConfig,
    environment: EnvironmentFamily,
) -> str | None:
    """Apply the environment's floor clearance and initialization callback."""
    mujoco.mj_forward(model, data)
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    clearance = environment.initial_floor_clearance
    if floor_id >= 0 and clearance is not None:
        failure = lift_to_floor_clearance(model, data, floor_id, clearance)
        if failure is not None:
            return f"{environment.name} {failure}"
    callback = environment.initialization_callback
    if callback is not None:
        failure = callback(model, data, config)
        if failure is not None:
            return failure
        mujoco.mj_forward(model, data)
    return None


def settle_model(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: EvaluationConfig,
) -> str | None:
    """Settle passively for the task's fixed duration or until sustained rest.

    Tasks with a rest window require continuous floor contact and low speeds
    for the root and all joints (m/s or rad/s). The window
    can overlap the minimum settling time. A creature not at rest by
    ``max_settle_seconds`` fails, unless the config sets ``require_rest`` to
    false: then it settles on with artificial damping (``_damped_relax``)
    until at rest, its velocities are cleared, and the episode starts.
    """
    dt = model.opt.timestep
    minimum = math.ceil(config.settle_seconds / dt)
    limit = minimum
    rest_steps = math.ceil(getattr(config, "rest_seconds", 0.0) / dt)
    if rest_steps:
        limit = math.ceil(config.max_settle_seconds / dt)
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if floor_id < 0:
            return "Settling at rest requires a floor."
        quiet_steps = 0

    for step in range(1, limit + 1):
        previous_time = float(data.time)
        mujoco.mj_step(model, data)
        if (
            config.disallow_collision
            and has_nonparent_self_collision(model, data)
        ):
            return DISALLOWED_COLLISION_REASON
        failure = simulation_failure_reason(data, previous_time, config)
        if failure is not None:
            return f"{failure} while settling."
        if not rest_steps or step <= minimum - rest_steps:
            continue
        if not _at_rest(model, data, config, floor_id):
            quiet_steps = 0
            continue
        quiet_steps += 1
        if quiet_steps >= rest_steps:
            # mj_step can leave contacts one step behind the integrated pose.
            mujoco.mj_forward(model, data)
            if has_floor_contact(model, data, floor_id):
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                return None
            quiet_steps = 0
    if rest_steps and not getattr(config, "require_rest", True):
        # A creature that rocks or rolls forever on its rounded parts (condim-3
        # contacts have no rolling resistance) starts from a standstill at the
        # bottom of its swing instead of failing, so it cannot coast for credit.
        return _damped_relax(model, data, config, floor_id, rest_steps)
    if rest_steps:
        return (
            "Creature did not come to rest on the floor within "
            f"{config.max_settle_seconds:g} s."
        )
    return None


def _damped_relax(model, data, config, floor_id: int, rest_steps: int) -> str | None:
    """Settle with artificial damping until at rest, then clear velocities.

    Velocities decay by ``DAMPED_RELAX_RATE`` per second on top of the
    physics, for at most ``DAMPED_RELAX_SECONDS`` or until the creature has
    been at rest for ``rest_steps`` steps.
    """
    dt = model.opt.timestep
    decay = math.exp(-DAMPED_RELAX_RATE * dt)
    quiet_steps = 0
    for _ in range(math.ceil(DAMPED_RELAX_SECONDS / dt)):
        previous_time = float(data.time)
        mujoco.mj_step(model, data)
        data.qvel[:] *= decay
        if config.disallow_collision and has_nonparent_self_collision(model, data):
            return DISALLOWED_COLLISION_REASON
        failure = simulation_failure_reason(data, previous_time, config)
        if failure is not None:
            return f"{failure} while settling."
        quiet_steps = quiet_steps + 1 if _at_rest(model, data, config, floor_id) else 0
        if quiet_steps >= rest_steps:
            break
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    return None


def _at_rest(model, data, config, floor_id: int) -> bool:
    # The free root has three linear and three angular velocities. A slowly
    # tipping root can still carry the whole creature through a large fall.
    velocity = data.qvel
    return (
        np.linalg.norm(velocity[:3]) <= config.rest_speed
        and np.linalg.norm(velocity[3:6]) <= config.rest_speed
        and np.all(np.abs(velocity[6:]) <= config.joint_rest_speed)
        and has_floor_contact(model, data, floor_id)
    )


def creature_height(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    creature_geom_ids = [
        geom_id
        for geom_id in range(model.ngeom)
        if model.geom_bodyid[geom_id] != 0
    ]
    if not creature_geom_ids:
        return 0.0
    lowest_z = min(
        _geom_lowest_world_z(model, data, geom_id)
        for geom_id in creature_geom_ids
    )
    highest_z = max(
        _geom_highest_world_z(model, data, geom_id)
        for geom_id in creature_geom_ids
    )
    return max(0.0, highest_z - lowest_z)


def mesh_geom_vertices(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    """A mesh geom's vertices in the geom's own frame."""
    mesh_id = int(model.geom_dataid[geom_id])
    start = int(model.mesh_vertadr[mesh_id])
    return model.mesh_vert[start:start + int(model.mesh_vertnum[mesh_id])]


def mesh_hull_volume(model: mujoco.MjModel, mesh_id: int) -> float:
    """Volume of the convex hull MuJoCo built for a mesh (what it collides)."""
    graph_start = int(model.mesh_graphadr[mesh_id])
    vertices = model.mesh_vert[
        int(model.mesh_vertadr[mesh_id]):
        int(model.mesh_vertadr[mesh_id]) + int(model.mesh_vertnum[mesh_id])
    ]
    if graph_start < 0:
        start = int(model.mesh_faceadr[mesh_id])
        faces = model.mesh_face[start:start + int(model.mesh_facenum[mesh_id])]
    else:
        # mesh_graph: numvert, numface, vert_edgeadr[numvert],
        # vert_globalid[numvert], edge_localid[numvert + 3 numface],
        # face_globalid[3 numface].
        graph = model.mesh_graph[graph_start:]
        vertex_count, face_count = int(graph[0]), int(graph[1])
        face_start = 2 + 3 * vertex_count + 3 * face_count
        faces = graph[face_start:face_start + 3 * face_count].reshape(-1, 3)
    triangles = vertices[faces]
    return abs(float(np.linalg.det(triangles).sum())) / 6.0


def _geom_highest_world_z(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
) -> float:
    if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH:
        return float(data.geom_xpos[geom_id, 2]) + float(
            np.max(mesh_geom_vertices(model, geom_id) @ data.geom_xmat[geom_id, 6:9])
        )
    return float(data.geom_xpos[geom_id, 2]) + _geom_vertical_half_extent(
        model, data, geom_id
    )


def _geom_vertical_half_extent(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
) -> float:
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    geom_type = model.geom_type[geom_id]
    size = model.geom_size[geom_id]
    if geom_type in {
        mujoco.mjtGeom.mjGEOM_BOX,
        mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    }:
        return float(np.abs(rotation[2]) @ size[:3])
    if geom_type in {
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
    }:
        radius = float(size[0])
        half_length = float(size[1])
        axis_vertical = float(rotation[2, 2])
        radial_vertical = math.sqrt(max(0.0, 1.0 - axis_vertical * axis_vertical))
        return abs(axis_vertical) * half_length + radius * radial_vertical
    return float(np.max(size[:3]))


def _geom_lowest_world_z(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
) -> float:
    if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH:
        return float(data.geom_xpos[geom_id, 2]) + float(
            np.min(mesh_geom_vertices(model, geom_id) @ data.geom_xmat[geom_id, 6:9])
        )
    return float(data.geom_xpos[geom_id, 2]) - _geom_vertical_half_extent(
        model, data, geom_id
    )


def has_floor_contact(
    model: mujoco.MjModel, data: mujoco.MjData, floor_id: int
) -> bool:
    for contact in data.contact:
        if floor_id not in contact.geom:
            continue
        first_geom, second_geom = map(int, contact.geom)
        other_geom = second_geom if first_geom == floor_id else first_geom
        if other_geom >= 0 and model.geom_bodyid[other_geom] != 0:
            return True
    return False


def has_floor_penetration(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    floor_id: int,
) -> bool:
    for contact in data.contact:
        if floor_id in contact.geom and float(contact.dist) < 0.0:
            return True
    return False


def has_nonparent_self_collision(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root_body_id: int | None = None,
) -> bool:
    """Whether two non-adjacent parts of one creature touch.

    Contacts between different creatures (or a creature and an object) are not
    self-collisions: both parts must belong to the same kinematic tree. With
    ``root_body_id``, only that creature is checked.
    """
    for contact in data.contact:
        first_geom, second_geom = map(int, contact.geom)
        if first_geom < 0 or second_geom < 0:
            continue
        first_body = int(model.geom_bodyid[first_geom])
        second_body = int(model.geom_bodyid[second_geom])
        if first_body == 0 or second_body == 0 or first_body == second_body:
            continue
        tree = int(model.body_rootid[first_body])
        if tree != int(model.body_rootid[second_body]):
            continue
        if root_body_id is not None and tree != root_body_id:
            continue
        if (
            model.body_parentid[first_body] == second_body
            or model.body_parentid[second_body] == first_body
        ):
            continue
        return True
    return False


def simulation_failure_reason(
    data: mujoco.MjData,
    previous_time: float,
    config: EvaluationConfig,
    qpos_ids=None,
    dof_ids=None,
) -> str | None:
    """Reason the state is unusable (non-finite or beyond the config limits), or None.

    ``qpos_ids`` and ``dof_ids`` (index arrays) restrict the check to one
    creature of a model that holds several; the time check always applies.
    """
    if not math.isfinite(float(data.time)) or data.time <= previous_time:
        return NUMERICAL_INSTABILITY_REASON
    qpos = data.qpos if qpos_ids is None else data.qpos[qpos_ids]
    qvel = data.qvel if dof_ids is None else data.qvel[dof_ids]
    qacc = data.qacc if dof_ids is None else data.qacc[dof_ids]
    if not _array_is_stable(qpos, config.max_abs_state_value):
        return NUMERICAL_INSTABILITY_REASON
    if not _array_is_stable(qvel, config.max_abs_velocity):
        return NUMERICAL_INSTABILITY_REASON
    if not _array_is_stable(qacc, config.max_abs_acceleration):
        return NUMERICAL_INSTABILITY_REASON
    return None


def _array_is_stable(values, max_abs_value: float):
    return bool(np.all(np.isfinite(values)) and np.all(np.abs(values) <= max_abs_value))
