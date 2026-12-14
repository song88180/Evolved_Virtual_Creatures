"""One head-to-head match: two creatures and a cube in a single simulation.

``evaluate_match`` scores two genotypes against each other on a contest task
(see ``evc3d.evolution_tasks.contests``); ``evc3d.competition`` pairs a whole
population into matches. ``Match`` is the scene itself, also used to watch a
match (``evc3d.scene``): it builds both creatures into one model, places them
on opposite sides of a cube, settles them, and steps them together.

Collision bits. Every creature must touch the floor and the cube; the two
creatures must also touch each other, but the parts of one creature collide
with each other only when the task asks for it (``config.self_collision``).
The second creature therefore gets its own type bit, ``OPPONENT_BIT``, which
the first creature (and the cube) collide with. The bit values assume the
walking environment (floor type 1, floor affinity 2, creature type 2).

Placement. The first creature starts on the -X side facing +X, the second is
turned 180 degrees about Z on the +X side, so the cube lies straight ahead of
both. As in Sims's paper, each creature first relaxes under gravity far from
the cube (so it cannot sprawl or topple toward the cube after being placed),
then is slid along X until its nearest part is ``start_gap`` from the cube's
near face (measured to the cube's center), whatever its shape, and starts at rest.

Failures are attributed to one creature when possible (unbuildable, numerically
unstable, a disallowed self-collision), and the other is then scored as if the
match ended in a tie at that moment. A failure of the cube's own state is
blamed on both.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np

from .control import (
    BrainRuntime,
    NeuralRuntime,
    actuator_ids_for_controllers,
    apply_controller,
    create_brain_runtime,
)
from .controller_spec import ActuatorController
from .evaluation import check_buildable
from .evolution_tasks import shared as task_shared
from .genotype import Genotype
from .graph_analysis import PhenotypeBuildAbort
from .phenotype import PhenotypeBuilder, vec_to_str
from .simulation import (
    creature_geom_ids,
    has_nonparent_self_collision,
    lift_to_floor_clearance,
    root_free_joint,
    simulation_failure_reason,
)

CUBE_BODY = "cube"
CUBE_GEOM = "cube_geom"
# A tiny geom at the cube's center: creature distances are measured to it.
CUBE_CENTER_GEOM = "cube_center"
CUBE_RGBA = "0.85 0.2 0.25 1"
SETTLE_FAILURE_REASON = "Creature did not come to rest while settling."
DRIFT_FAILURE_REASON = "Creature moved too far while settling."
PROBE_RADIUS = 1e-3
# Distances are floored here so the control factor and the score stay defined.
MIN_CUBE_DISTANCE = 1e-3
MAX_MEASURED_DISTANCE = 100.0

FIRST_CREATURE_PREFIX = "a_"
SECOND_CREATURE_PREFIX = "b_"
OPPONENT_BIT = 8
CUBE_CONTYPE = 4
# Creatures relax this far (m) from the cube's near face before being slid in.
RELAX_DISTANCE = 2.5
_WALKING_BITS = (1, 2, 2)  # floor contype, floor conaffinity, creature contype
_JOINT_QPOS_SIZE = {
    mujoco.mjtJoint.mjJNT_FREE: 7,
    mujoco.mjtJoint.mjJNT_BALL: 4,
    mujoco.mjtJoint.mjJNT_SLIDE: 1,
    mujoco.mjtJoint.mjJNT_HINGE: 1,
}


class MatchBuildFailure(Exception):
    """A match could not be built; ``failures`` holds each creature's reason (or None)."""

    def __init__(self, failures: tuple[str | None, str | None]):
        super().__init__("; ".join(reason for reason in failures if reason))
        self.failures = failures


@dataclass
class Contestant:
    """One creature of a match: its handles in the shared model and its controller."""

    builder: PhenotypeBuilder
    root_body_id: int
    body_ids: np.ndarray
    geom_ids: list[int]
    qpos_ids: np.ndarray
    dof_ids: np.ndarray
    actuator_ids: list[int]
    gear_norms: np.ndarray
    brain: BrainRuntime | NeuralRuntime | None
    # +1 when the cube lies toward +X of the creature, -1 toward -X.
    toward_cube: float
    body_count: int
    total_volume: float
    placed_center_of_mass: np.ndarray | None = None
    start_center_of_mass: np.ndarray | None = None
    control_energy: float = 0.0
    angular_speed_sum: float = 0.0

    @property
    def controllers(self) -> list[ActuatorController]:
        return self.builder.actuator_controllers

    def center_of_mass(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        masses = model.body_mass[self.body_ids]
        return (data.xipos[self.body_ids] * masses[:, None]).sum(axis=0) / masses.sum()


@dataclass
class MatchOutcome:
    """What a match measured: per-creature metrics, and who failed and why."""

    metrics: list[dict | None]
    failures: dict[int, str]


def contest_collision_bits(
    environment, self_collision: bool
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """``(contype, conaffinity)`` of the first creature, the second, and the cube."""
    expected = (
        environment.floor_contype,
        environment.floor_conaffinity,
        environment.creature_contype,
    )
    if expected != _WALKING_BITS:
        raise ValueError(
            f"Contests need the walking environment's collision bits; "
            f"{environment.name!r} has floor/creature bits {expected}."
        )
    own = 2 if self_collision else 0
    other = OPPONENT_BIT if self_collision else 0
    first = (2, 1 | OPPONENT_BIT | own)
    second = (OPPONENT_BIT, 1 | 2 | other)
    cube = (CUBE_CONTYPE, 1 | 2 | OPPONENT_BIT)
    return first, second, cube


def _add_cube(worldbody: ET.Element, definition, bits: tuple[int, int]) -> None:
    """Add the cube, resting on the floor at the origin, and its center probe."""
    config, environment = definition.config, definition.environment
    half = config.cube_size / 2.0
    body = ET.SubElement(worldbody, "body")
    body.set("name", CUBE_BODY)
    body.set("pos", vec_to_str((0.0, 0.0, environment.floor_position[2] + half)))
    joint = ET.SubElement(body, "joint")
    joint.set("name", f"{CUBE_BODY}_joint")
    joint.set("type", "free")
    joint.set("limited", "false")
    joint.set("damping", "0")
    geom = ET.SubElement(body, "geom")
    geom.set("name", CUBE_GEOM)
    geom.set("type", "box")
    geom.set("size", vec_to_str((half, half, half)))
    geom.set("density", str(config.cube_density))
    geom.set("contype", str(bits[0]))
    geom.set("conaffinity", str(bits[1]))
    geom.set("rgba", CUBE_RGBA)
    probe = ET.SubElement(body, "geom")
    probe.set("name", CUBE_CENTER_GEOM)
    probe.set("type", "sphere")
    probe.set("size", str(PROBE_RADIUS))
    probe.set("density", "1")
    probe.set("contype", "0")
    probe.set("conaffinity", "0")
    probe.set("rgba", "0 0 0 0")


def wraps_cube(
    contact_position: np.ndarray, cube_center: np.ndarray, center_of_mass: np.ndarray
) -> bool:
    """Whether a contact lies on the side of the cube opposite the creature's center of mass.

    A creature that reaches around the cube touches it there; one that only
    pushes touches the side facing its own body.
    """
    return float((contact_position - cube_center) @ (center_of_mass - cube_center)) < 0.0


def _id(model: mujoco.MjModel, kind, name: str) -> int:
    return mujoco.mj_name2id(model, kind, name)


class Match:
    """Two creatures, a cube and a floor in one MuJoCo model.

    Build with ``build_match``; ``start`` places and settles the scene, then
    ``run`` simulates the contest, or a viewer steps it with ``apply_controls``.
    """

    def __init__(
        self,
        genotypes: tuple[Genotype, Genotype],
        definition: task_shared.TaskDefinition,
    ):
        self.definition = definition
        self.config = definition.config
        self.environment = definition.environment

        # Reject unbuildable creatures one by one first, so each is blamed alone.
        solo = [check_buildable(genotype, definition) for genotype in genotypes]
        if any(isinstance(item, str) for item in solo):
            raise MatchBuildFailure(
                tuple(item if isinstance(item, str) else None for item in solo)
            )

        self_collision = self.config.self_collision or self.config.disallow_collision
        first_bits, second_bits, cube_bits = contest_collision_bits(
            self.environment, self_collision
        )
        builders = (
            PhenotypeBuilder(
                genotypes[0], definition, FIRST_CREATURE_PREFIX, first_bits
            ),
            PhenotypeBuilder(
                genotypes[1], definition, SECOND_CREATURE_PREFIX, second_bits
            ),
        )
        try:
            mjcf = builders[0].build(
                companions=[builders[1]],
                arena=lambda worldbody: _add_cube(worldbody, definition, cube_bits),
            )
            self.model = mujoco.MjModel.from_xml_string(mjcf)
        except (PhenotypeBuildAbort, ValueError) as error:
            raise MatchBuildFailure((str(error), str(error))) from error
        self.mjcf = mjcf
        self.data = mujoco.MjData(self.model)

        model = self.model
        self.floor_geom_id = _id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.cube_body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, CUBE_BODY)
        self.cube_geom_id = _id(model, mujoco.mjtObj.mjOBJ_GEOM, CUBE_GEOM)
        self.probe_geom_id = _id(model, mujoco.mjtObj.mjOBJ_GEOM, CUBE_CENTER_GEOM)
        self._cube_qpos_ids, self._cube_dof_ids = self._state_ids(
            np.array([self.cube_body_id])
        )
        self.contestants = tuple(
            self._contestant(builder, genotype, toward, item)
            for builder, genotype, toward, item in zip(
                builders, genotypes, (1.0, -1.0), solo
            )
        )

    def _state_ids(self, body_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Indices into qpos and qvel of the joints of ``body_ids``."""
        model = self.model
        qpos_ids: list[int] = []
        dof_ids: list[int] = []
        bodies = set(int(body) for body in body_ids)
        for joint_id in range(model.njnt):
            if int(model.jnt_bodyid[joint_id]) not in bodies:
                continue
            adr = int(model.jnt_qposadr[joint_id])
            qpos_ids.extend(range(adr, adr + _JOINT_QPOS_SIZE[int(model.jnt_type[joint_id])]))
            dof_adr = int(model.jnt_dofadr[joint_id])
            dof_count = 6 if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE else (
                3 if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_BALL else 1
            )
            dof_ids.extend(range(dof_adr, dof_adr + dof_count))
        return np.array(qpos_ids, dtype=int), np.array(dof_ids, dtype=int)

    def _contestant(self, builder, genotype, toward: float, solo) -> Contestant:
        model = self.model
        root_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, builder.root_body_name)
        body_ids = np.flatnonzero(model.body_rootid == root_id)
        qpos_ids, dof_ids = self._state_ids(body_ids)
        actuator_ids = actuator_ids_for_controllers(model, builder.actuator_controllers)
        body_count, total_volume = solo
        return Contestant(
            builder=builder,
            root_body_id=root_id,
            body_ids=body_ids,
            geom_ids=creature_geom_ids(model, root_id),
            qpos_ids=qpos_ids,
            dof_ids=dof_ids,
            actuator_ids=actuator_ids,
            gear_norms=np.linalg.norm(model.actuator_gear[actuator_ids], axis=1),
            brain=create_brain_runtime(
                model,
                builder.brain_spec,
                self.environment.physics_substeps,
                builder.actuator_controllers,
                builder.eyes,
            ),
            toward_cube=toward,
            body_count=body_count,
            total_volume=total_volume,
        )

    # -- starting a match --------------------------------------------------

    def start(self) -> dict[int, str]:
        """Place both creatures, let them settle, and return failures by side."""
        failures = self._place()
        if failures:
            return failures
        failures = self._settle()
        if failures:
            return failures
        self._slide_to_start_gap()
        self.data.time = 0.0
        for contestant in self.contestants:
            contestant.start_center_of_mass = contestant.center_of_mass(
                self.model, self.data
            )
        return {}

    def _place(self) -> dict[int, str]:
        model, data = self.model, self.data
        half = self.config.cube_size / 2.0
        mujoco.mj_forward(model, data)
        clearance = self.environment.initial_floor_clearance or 0.0
        failures: dict[int, str] = {}
        for side, contestant in enumerate(self.contestants):
            joint_id = root_free_joint(model, contestant.root_body_id)
            if joint_id is None:
                failures[side] = "creature has no free root joint."
                continue
            adr = int(model.jnt_qposadr[joint_id])
            # Face the cube: the second creature is turned 180 degrees about Z.
            yaw = 0.0 if contestant.toward_cube > 0 else math.pi
            turn = np.array((math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)))
            rotated = np.zeros(4)
            mujoco.mju_mulQuat(rotated, turn, model.qpos0[adr + 3:adr + 7])
            data.qpos[adr:adr + 3] = (0.0, 0.0, 0.0)
            data.qpos[adr + 3:adr + 7] = rotated
            mujoco.mj_forward(model, data)
            lift_to_floor_clearance(
                model, data, self.floor_geom_id, clearance, contestant.root_body_id
            )
            # Relax far from the cube; _slide_to_start_gap brings it in after.
            data.qpos[adr] += -contestant.toward_cube * (half + RELAX_DISTANCE)
            mujoco.mj_forward(model, data)
            contestant.placed_center_of_mass = contestant.center_of_mass(model, data)
        return failures

    def _slide_to_start_gap(self) -> None:
        """Slide each settled creature along X so its surface is ``start_gap`` from the cube.

        The gap is the creature's shortest distance to the cube's center (the
        scored distance, ``cube_distance``) minus half the cube's size, which
        is the gap to the near face for a creature approaching it head-on.
        The creature stays at rest: only its root position changes. A few
        passes absorb the difference between the gap along X and the nearest
        distance in any direction.
        """
        model, data = self.model, self.data
        half = self.config.cube_size / 2.0
        for contestant in self.contestants:
            joint_id = root_free_joint(model, contestant.root_body_id)
            adr = int(model.jnt_qposadr[joint_id])
            data.qvel[contestant.dof_ids] = 0.0
            for _ in range(4):
                mujoco.mj_forward(model, data)
                excess = self.cube_distance(contestant) - half - self.config.start_gap
                if abs(excess) < 1e-4:
                    break
                data.qpos[adr] += contestant.toward_cube * excess
        mujoco.mj_forward(model, data)

    def _at_rest(self, contestant: Contestant) -> bool:
        """Whether the creature rests on the floor: its root is nearly still and some part touches it."""
        model, data = self.model, self.data
        root_dof = int(model.jnt_dofadr[root_free_joint(model, contestant.root_body_id)])
        if float(np.linalg.norm(data.qvel[root_dof:root_dof + 3])) > self.config.rest_speed:
            return False
        own = set(contestant.geom_ids)
        for index in range(data.ncon):
            contact = data.contact[index]
            geoms = (int(contact.geom1), int(contact.geom2))
            if self.floor_geom_id in geoms and own.intersection(geoms):
                return True
        return False

    def _settle(self) -> dict[int, str]:
        """Let both creatures relax until they come to rest, or fail those that cannot.

        Runs at least ``settle_seconds``, then until each creature rests on the
        floor with its root moving no faster than ``rest_speed``, for at most
        ``max_settle_seconds``. A creature still airborne or moving then, or
        that ended more than ``max_settle_drift`` from where it was placed (for
        example thrown across the arena by overlapping parts pushing each
        other apart), fails: a match must start from a resting creature, not from stored
        energy. Slow sagging of passive joints does not count as moving.
        """
        dt = self.model.opt.timestep
        minimum = max(0, math.ceil(self.config.settle_seconds / dt))
        limit = max(minimum, math.ceil(self.config.max_settle_seconds / dt))
        for step in range(1, limit + 1):
            previous_time = float(self.data.time)
            mujoco.mj_step(self.model, self.data)
            failures = self._failures(previous_time)
            if failures:
                return {
                    side: (
                        reason
                        if reason == task_shared.DISALLOWED_COLLISION_REASON
                        else f"{reason} while settling."
                    )
                    for side, reason in failures.items()
                }
            if step >= minimum and all(self._at_rest(c) for c in self.contestants):
                return self._drift_failures()
        return {
            side: SETTLE_FAILURE_REASON
            for side, contestant in enumerate(self.contestants)
            if not self._at_rest(contestant)
        }

    def _drift_failures(self) -> dict[int, str]:
        """Fail creatures that moved far horizontally while relaxing (thrown by contact pops)."""
        failures = {}
        for side, contestant in enumerate(self.contestants):
            moved = contestant.center_of_mass(self.model, self.data) - contestant.placed_center_of_mass
            if float(np.linalg.norm(moved[:2])) > self.config.max_settle_drift:
                failures[side] = DRIFT_FAILURE_REASON
        return failures

    # -- stepping ------------------------------------------------------------

    def apply_controls(self) -> None:
        """Write both creatures' controls for one control step."""
        for contestant in self.contestants:
            apply_controller(
                self.model, self.data, contestant.controllers, contestant.brain
            )

    def _failures(self, previous_time: float) -> dict[int, str]:
        model, data, config = self.model, self.data, self.config
        failures: dict[int, str] = {}
        for side, contestant in enumerate(self.contestants):
            reason = simulation_failure_reason(
                data, previous_time, config, contestant.qpos_ids, contestant.dof_ids
            )
            if reason is None and config.disallow_collision and has_nonparent_self_collision(
                model, data, contestant.root_body_id
            ):
                reason = task_shared.DISALLOWED_COLLISION_REASON
            if reason is not None:
                failures[side] = reason
        if not failures:
            reason = simulation_failure_reason(
                data, previous_time, config, self._cube_qpos_ids, self._cube_dof_ids
            )
            if reason is not None:
                failures = {0: reason, 1: reason}
        return failures

    def run(self) -> MatchOutcome:
        """Simulate the contest from the started state and measure both creatures."""
        model, data, config = self.model, self.data, self.config
        substeps = self.environment.physics_substeps
        max_steps = max(1, math.ceil(config.episode_seconds / model.opt.timestep))
        previous_time = float(data.time)
        idle_seconds = 0.0
        failures: dict[int, str] = {}
        for step in range(max_steps):
            if data.time >= config.episode_seconds:
                break
            if step % substeps == 0:
                self.apply_controls()
            ctrl = data.ctrl.copy()
            mujoco.mj_step(model, data)
            failures = self._failures(previous_time)
            if failures:
                break
            dt = float(data.time) - previous_time
            previous_time = float(data.time)
            for contestant in self.contestants:
                effort = ctrl[contestant.actuator_ids] * contestant.gear_norms
                contestant.control_energy += dt * float(effort @ effort)
                root_dof = int(model.jnt_dofadr[root_free_joint(model, contestant.root_body_id)])
                contestant.angular_speed_sum += float(
                    np.linalg.norm(data.qvel[root_dof + 3:root_dof + 6])
                )
            if config.idle_stop_seconds > 0.0:
                moving = float(np.max(np.abs(data.qvel))) > config.idle_speed
                idle_seconds = 0.0 if moving else idle_seconds + dt
                if idle_seconds >= config.idle_stop_seconds:
                    break
        # Derived positions lag one step behind mj_step; refresh before measuring.
        mujoco.mj_forward(model, data)
        steps_taken = max(1, round(float(data.time) / model.opt.timestep))
        metrics = [
            None if side in failures else self._metrics(side, steps_taken)
            for side in range(2)
        ]
        return MatchOutcome(metrics, failures)

    # -- measuring -------------------------------------------------------------

    def cube_distance(self, contestant: Contestant) -> float:
        """Shortest distance from the creature's surface to the cube's center."""
        fromto = np.zeros(6)
        nearest = min(
            mujoco.mj_geomDistance(
                self.model, self.data, geom_id, self.probe_geom_id,
                MAX_MEASURED_DISTANCE, fromto,
            )
            for geom_id in contestant.geom_ids
        )
        return max(float(nearest), MIN_CUBE_DISTANCE)

    def touches_cube(self, contestant: Contestant) -> tuple[bool, bool]:
        """``(touching, controlling)``: touching the cube, and from the side
        opposite the creature's center of mass (wrapped around it)."""
        data = self.data
        cube_center = data.xpos[self.cube_body_id]
        center_of_mass = contestant.center_of_mass(self.model, data)
        own = set(contestant.geom_ids)
        touching = controlling = False
        for index in range(data.ncon):
            contact = data.contact[index]
            geoms = (int(contact.geom1), int(contact.geom2))
            if self.cube_geom_id not in geoms or not own.intersection(geoms):
                continue
            touching = True
            if wraps_cube(contact.pos, cube_center, center_of_mass):
                controlling = True
        return touching, controlling

    def _metrics(self, side: int, steps_taken: int) -> dict:
        model, data, config = self.model, self.data, self.config
        contestant = self.contestants[side]
        seconds = max(float(data.time), model.opt.timestep)
        displacement = (
            contestant.center_of_mass(model, data) - contestant.start_center_of_mass
        )
        displacement[2] = 0.0
        forward = float(displacement[0]) * contestant.toward_cube
        distance = self.cube_distance(contestant)
        touching, controlling = self.touches_cube(contestant)
        origin_distance = float(np.linalg.norm(displacement))
        return dict(
            origin_distance=origin_distance,
            average_origin_speed=origin_distance / seconds,
            forward_distance=forward,
            average_forward_speed=forward / seconds,
            sideways_drift_speed=abs(float(displacement[1])) / seconds,
            control_energy=contestant.control_energy,
            mean_angular_speed=contestant.angular_speed_sum / steps_taken,
            simulated_seconds=seconds,
            actuator_count=len(contestant.actuator_ids),
            body_count=contestant.body_count,
            total_volume=contestant.total_volume,
            cube_distance=distance,
            adjusted_cube_distance=(
                distance * config.control_distance_factor if controlling else distance
            ),
            cube_contact=1.0 if touching else 0.0,
            cube_control=1.0 if controlling else 0.0,
        )


def build_match(
    genotypes: tuple[Genotype, Genotype],
    definition: task_shared.TaskDefinition,
) -> Match:
    """Build the scene for two genotypes; raises ``MatchBuildFailure``."""
    if not definition.is_contest:
        raise ValueError(f"Task {definition.name!r} is not a contest.")
    return Match(genotypes, definition)


def evaluate_match(
    genotype_a: Genotype,
    genotype_b: Genotype,
    definition: task_shared.TaskDefinition,
) -> tuple:
    """Play one match and return ``(result_a, result_b)`` as the task's results.

    ``genotype_a`` starts on the -X side. A creature that fails gets the task's
    failed result. A creature whose opponent failed is scored as if the match
    ended in a tie at that moment, or gets ``None`` when the match never
    started (the opponent was unbuildable).
    """
    config = definition.config

    def failed(reason):
        return None if reason is None else definition.failed_task_callback(config, reason)

    try:
        match = build_match((genotype_a, genotype_b), definition)
    except MatchBuildFailure as error:
        return tuple(failed(reason) for reason in error.failures)
    failures = match.start()
    outcome = MatchOutcome([None, None], failures) if failures else match.run()

    results = []
    for side in range(2):
        if side in outcome.failures:
            results.append(failed(outcome.failures[side]))
            continue
        own = outcome.metrics[side]
        if own is None:  # the match never started
            results.append(None)
            continue
        opponent = outcome.metrics[1 - side] or own
        result = definition.fitness_callback(config, own, opponent)
        if not math.isfinite(result.fitness):
            result = failed("Simulation produced a non-finite fitness.")
        results.append(result)
    return tuple(results)
