"""Apply actuator controllers to a running MuJoCo simulation."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .brain_functions import clamp_signal, evaluate_neuron, initial_state
from .brain_genes import SENSOR_ANGLE, SENSOR_LIGHT
from .controller_spec import (
    OUTPUT_SMOOTHING,
    ActuatorController,
    BrainSpec,
    EyeSpec,
)
from .light import LIGHT_CHANNELS, LIGHT_SIGNALS_PER_EYE, LIGHT_SOURCE_SITE, eye_reading

BRAIN_STEPS_PER_CONTROL_STEP = 2


def actuator_ids_for_controllers(
    model: mujoco.MjModel,
    actuator_controllers: list[ActuatorController],
) -> list[int]:
    return [
        actuator_id
        for controller in actuator_controllers
        for actuator_id in _actuator_ids_for_controller(model, controller)
    ]


def apply_controller(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    actuator_controllers: list[ActuatorController],
    brain: "BrainRuntime | NeuralRuntime | None" = None,
) -> None:
    """Write ``data.ctrl`` for one control step.

    Graph-mode controllers are driven together by ``brain`` (a fresh
    ``BrainRuntime`` per episode), so they are skipped in the per-joint loop.
    Neural controllers with memory take their state from ``brain`` when it is a
    ``NeuralRuntime``.
    """
    if isinstance(brain, BrainRuntime):
        brain.step(model, data)
    neural_runtime = brain if isinstance(brain, NeuralRuntime) else None
    eye_inputs = (
        neural_runtime.eyes.read(model, data)
        if neural_runtime is not None and neural_runtime.eyes is not None
        else None
    )
    floor_contact_bodies: set[int] | None = None
    for controller in actuator_controllers:
        if controller.control_mode == "graph":
            continue
        actuator_ids = _actuator_ids_for_controller(model, controller)
        if controller.control_mode == "sine":
            _apply_sine_controller(data, actuator_ids, controller)
        elif controller.control_mode == "neural":
            if controller.neural_spec.has("contact") and floor_contact_bodies is None:
                floor_contact_bodies = _floor_contact_bodies(model, data)
            _apply_neural_controller(
                model, data, actuator_ids, controller,
                neural_runtime, floor_contact_bodies or set(), eye_inputs,
            )
        else:
            raise ValueError(f"Unknown control mode: {controller.control_mode!r}")


def _apply_sine_controller(
    data: mujoco.MjData,
    actuator_ids: list[int],
    controller: ActuatorController,
) -> None:
    value = controller.amp * math.sin(controller.freq * data.time + controller.phase)
    for actuator_id in actuator_ids:
        data.ctrl[actuator_id] = value


# Typical magnitudes used by the ``norm`` neural feature: tanh(value / scale).
JOINT_VELOCITY_SCALE = 10.0  # rad/s or m/s; evolved walkers reach 30+ rad/s (p90)
ROOT_LINEAR_VELOCITY_SCALE = 1.0  # m/s
ROOT_ANGULAR_VELOCITY_SCALE = 3.0  # rad/s


class EyeReader:
    """Reads every eye's light signals (``evc3d.light``) from a running model.

    ``read`` returns ``3 * len(eyes)`` values in build order: each eye's
    intensity, azimuth and elevation. A pursuit match supplies the other
    creature's center of mass in place of the light site.
    """

    def __init__(self, model: mujoco.MjModel, eyes: list[EyeSpec]):
        self.opponent_root_id: int | None = None
        self.source_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, LIGHT_SOURCE_SITE
        )
        self.eyes: list[tuple[int, float]] = []
        for eye in eyes:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, eye.body_name)
            if body_id < 0:
                raise ValueError(f"Unknown eye body: {eye.body_name!r}")
            self.eyes.append((body_id, eye.reflection_determinant))
        self.values = np.zeros(LIGHT_SIGNALS_PER_EYE * len(self.eyes))

    def read(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        if self.opponent_root_id is not None:
            source = data.subtree_com[self.opponent_root_id]
        elif self.source_id >= 0:
            source = data.site_xpos[self.source_id]
        else:
            self.values[:] = 0.0
            return self.values
        for index, (body_id, determinant) in enumerate(self.eyes):
            start = LIGHT_SIGNALS_PER_EYE * index
            self.values[start:start + LIGHT_SIGNALS_PER_EYE] = eye_reading(
                data.xpos[body_id],
                data.xmat[body_id].reshape(3, 3),
                source,
                determinant,
            )
        return self.values


class NeuralRuntime:
    """Per-episode memory and sensing of neural controllers that need it.

    Holds each such joint's previous output and previous hidden activations
    (for the ``prev_output``, ``recurrent`` and ``smooth`` features), and the
    eye reader when the creature has eyes. Create a new one for every episode.

    Each joint network reads the eyes nearest-first: ordered by distance from
    the joint's body to each eye in the episode's starting pose (ties in build
    order). Mirrored limbs then read their own side's eye first, so a
    symmetric network can steer toward a light off to one side.
    """

    def __init__(
        self,
        controllers: list[ActuatorController],
        eyes: "EyeReader | None" = None,
    ):
        self.states: dict[str, dict[str, np.ndarray]] = {
            controller.joint_name: _fresh_neural_state(controller)
            for controller in controllers
            if controller.control_mode == "neural" and controller.neural_spec.stateful
        }
        self.eyes = eyes
        self._eye_orders: dict[str, np.ndarray] = {}

    def eye_inputs_for(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controller: ActuatorController,
        eye_inputs: np.ndarray,
    ) -> np.ndarray:
        """``eye_inputs`` reordered nearest-eye-first for ``controller``'s joint.

        The order is fixed on the first call of the episode, from that pose.
        """
        order = self._eye_orders.get(controller.joint_name)
        if order is None:
            joint_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, controller.joint_name
            )
            body = data.xpos[int(model.jnt_bodyid[joint_id])]
            distances = [
                round(float(np.linalg.norm(data.xpos[eye_body] - body)), 9)
                for eye_body, _ in self.eyes.eyes
            ]
            ranked = sorted(range(len(distances)), key=lambda i: (distances[i], i))
            order = np.array(
                [LIGHT_SIGNALS_PER_EYE * i + k for i in ranked for k in range(LIGHT_SIGNALS_PER_EYE)],
                dtype=int,
            )
            self._eye_orders[controller.joint_name] = order
        return eye_inputs[order]


def _fresh_neural_state(controller: ActuatorController) -> dict[str, np.ndarray]:
    return {
        "output": np.zeros(len(controller.motor_names)),
        "hidden": np.zeros(controller.neural_spec.hidden_size),
    }


def _apply_neural_controller(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    actuator_ids: list[int],
    controller: ActuatorController,
    runtime: "NeuralRuntime | None" = None,
    floor_contact_bodies: set[int] | None = None,
    eye_inputs: np.ndarray | None = None,
) -> None:
    spec = controller.neural_spec
    state = None
    if spec.stateful:
        state = runtime.states.get(controller.joint_name) if runtime else None
        if state is None:  # no episode runtime: memory lasts one call only
            state = _fresh_neural_state(controller)
    observation = _neural_observation(
        model, data, controller, floor_contact_bodies or set(), state
    )
    hidden_input = (
        np.asarray(controller.neural_w1, dtype=float) @ observation
        + np.asarray(controller.neural_b1, dtype=float)
    )
    if controller.neural_eye_w1 and eye_inputs is not None and eye_inputs.size:
        if runtime is not None and runtime.eyes is not None:
            eye_inputs = runtime.eye_inputs_for(model, data, controller, eye_inputs)
        # Weights may cover fewer or more eyes than the body has: missing
        # columns read as zero and extra columns are ignored.
        eye_weights = np.asarray(controller.neural_eye_w1, dtype=float)
        count = min(eye_weights.shape[1], eye_inputs.size)
        hidden_input += eye_weights[:, :count] @ eye_inputs[:count]
    hidden = np.tanh(hidden_input)
    raw_outputs = np.tanh(
        np.asarray(controller.neural_w2, dtype=float) @ hidden
        + np.asarray(controller.neural_b2, dtype=float)
    )
    if state is not None:
        if spec.has("smooth"):
            raw_outputs = state["output"] + OUTPUT_SMOOTHING * (raw_outputs - state["output"])
        state["output"] = raw_outputs
        state["hidden"] = hidden
    for actuator_id, raw_output, ctrlrange in zip(
        actuator_ids,
        raw_outputs,
        controller.ctrlranges,
    ):
        data.ctrl[actuator_id] = _scale_unit_output(float(raw_output), ctrlrange)


def _neural_observation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: ActuatorController,
    floor_contact_bodies: set[int],
    state: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Network input: bias, joint state, root state, oscillator, then optional features."""
    spec = controller.neural_spec
    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        controller.joint_name,
    )
    if joint_id < 0:
        raise ValueError(f"Unknown joint for controller: {controller.joint_name!r}")

    qpos_adr = int(model.jnt_qposadr[joint_id])
    qvel_adr = int(model.jnt_dofadr[joint_id])
    if controller.joint_type == "ball":
        joint_position = data.qpos[qpos_adr:qpos_adr + 4]
        joint_velocity = data.qvel[qvel_adr:qvel_adr + 3]
    else:
        joint_position = data.qpos[qpos_adr:qpos_adr + 1]
        joint_velocity = data.qvel[qvel_adr:qvel_adr + 1]

    # The root of this joint's creature (body 1 unless several share the model).
    root_body_id = int(model.body_rootid[model.jnt_bodyid[joint_id]])
    root_rotation = data.xmat[root_body_id].reshape(3, 3)
    root_angular_velocity = data.cvel[root_body_id, :3]
    root_linear_velocity = data.cvel[root_body_id, 3:6]
    if spec.has("local"):
        # Gravity direction and velocities as the root body sees them.
        root_up = root_rotation[2, :]
        root_linear_velocity = root_rotation.T @ root_linear_velocity
        root_angular_velocity = root_rotation.T @ root_angular_velocity
    else:
        root_up = root_rotation[:, 2]
    if spec.has("norm"):
        joint_velocity = np.tanh(joint_velocity / JOINT_VELOCITY_SCALE)
        root_linear_velocity = np.tanh(root_linear_velocity / ROOT_LINEAR_VELOCITY_SCALE)
        root_angular_velocity = np.tanh(root_angular_velocity / ROOT_ANGULAR_VELOCITY_SCALE)

    parts = [
        np.asarray((1.0,), dtype=float),
        np.asarray(joint_position, dtype=float),
        np.asarray(joint_velocity, dtype=float),
        np.asarray(root_up, dtype=float),
        np.asarray(root_linear_velocity, dtype=float),
        np.asarray(root_angular_velocity, dtype=float),
        np.asarray((math.sin(controller.oscillator_freq * data.time),), dtype=float),
    ]
    if spec.has("cos"):
        parts.append(np.asarray((math.cos(controller.oscillator_freq * data.time),)))
    if spec.has("parent_angle"):
        parts.append(np.asarray((_parent_joint_angle(model, data, joint_id),)))
    if spec.has("contact"):
        child_body = int(model.jnt_bodyid[joint_id])
        parts.append(np.asarray((1.0 if child_body in floor_contact_bodies else 0.0,)))
    if spec.has("prev_output"):
        parts.append(np.asarray(state["output"], dtype=float))
    if spec.has("recurrent"):
        parts.append(np.asarray(state["hidden"], dtype=float))
    return np.concatenate(parts)


def _parent_joint_angle(model: mujoco.MjModel, data: mujoco.MjData, joint_id: int) -> float:
    """Angle of the nearest articulated joint above this joint's body (0 if none)."""
    body = int(model.jnt_bodyid[joint_id])
    parent = int(model.body_parentid[body])
    while parent > 0:
        first = int(model.body_jntadr[parent])
        for joint in range(first, first + int(model.body_jntnum[parent])):
            joint_type = int(model.jnt_type[joint])
            adr = int(model.jnt_qposadr[joint])
            if joint_type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                return float(data.qpos[adr])
            if joint_type == mujoco.mjtJoint.mjJNT_BALL:
                rotation = _rotation_vector(data.qpos[adr:adr + 4])
                return math.sqrt(sum(component * component for component in rotation))
        parent = int(model.body_parentid[parent])
    return 0.0


def _floor_contact_bodies(model: mujoco.MjModel, data: mujoco.MjData) -> set[int]:
    """Bodies currently touching the world (the floor): contacts with the world body."""
    count = int(data.ncon)
    if count == 0:
        return set()
    first = model.geom_bodyid[data.contact.geom1[:count]]
    second = model.geom_bodyid[data.contact.geom2[:count]]
    bodies: set[int] = set()
    for a, b in zip(first, second):
        if a == 0 and b != 0:
            bodies.add(int(b))
        elif b == 0 and a != 0:
            bodies.add(int(a))
    return bodies


def _actuator_ids_for_controller(
    model: mujoco.MjModel,
    controller: ActuatorController,
) -> list[int]:
    return [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, motor_name)
        for motor_name in controller.motor_names
    ]


def _scale_unit_output(
    raw_output: float,
    ctrlrange: tuple[float, float],
) -> float:
    lower, upper = ctrlrange
    normalized = max(-1.0, min(1.0, raw_output))
    if lower <= 0.0 <= upper:
        if normalized >= 0.0:
            return normalized * upper
        return normalized * abs(lower)
    return lower + (normalized + 1.0) * 0.5 * (upper - lower)


def create_brain_runtime(
    model: mujoco.MjModel,
    spec: BrainSpec | None,
    physics_substeps: int = 1,
    controllers: list[ActuatorController] | None = None,
    eyes: list[EyeSpec] | None = None,
) -> "BrainRuntime | NeuralRuntime | None":
    """Return fresh per-episode controller memory, or None when nothing needs any.

    A graph brain gets a ``BrainRuntime`` (updates once per control step, which
    is ``physics_substeps`` MuJoCo steps long). Otherwise, when ``controllers``
    include neural networks with memory features, or read ``eyes``, a
    ``NeuralRuntime``. ``eyes`` is ``PhenotypeBuilder.eyes``; graph brains
    find their eyes in ``spec`` instead.
    """
    if spec is not None:
        return BrainRuntime(model, spec, model.opt.timestep * physics_substeps)
    neural = [c for c in controllers or () if c.control_mode == "neural"]
    eye_reader = (
        EyeReader(model, eyes)
        if eyes and any(c.neural_eye_w1 for c in neural)
        else None
    )
    if eye_reader is not None or any(c.neural_spec.stateful for c in neural):
        return NeuralRuntime(controllers, eye_reader)
    return None


class BrainRuntime:
    """Runs a compiled graph brain: sensors -> neurons (2 brain steps) -> effectors.

    Holds all neuron state, so create a new one for every episode. Signals
    live in one list: neuron outputs first, then the sensors the brain uses.
    """

    def __init__(self, model: mujoco.MjModel, spec: BrainSpec, control_dt: float):
        self.spec = spec
        self.dt = control_dt / BRAIN_STEPS_PER_CONTROL_STEP
        self.neuron_count = len(spec.neurons)
        self.signals = [0.0] * (self.neuron_count + len(spec.sensors))
        self.states = [initial_state(neuron.function) for neuron in spec.neurons]
        self.actuator_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, effector.motor_name)
            for effector in spec.effectors
        ]
        self._angle_sensors: list[tuple[int, int, int, bool]] = []
        # (slot, eye body id, channel index, reflection determinant)
        self._light_sensors: list[tuple[int, int, int, float]] = []
        self.opponent_root_id: int | None = None
        self._light_source_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, LIGHT_SOURCE_SITE
        )
        self._contact_sensors: dict[tuple[int, str], int] = {}
        self._contact_bodies: dict[int, int] = {}  # geom id -> body id
        for offset, sensor in enumerate(spec.sensors):
            slot = self.neuron_count + offset
            if sensor.kind == SENSOR_ANGLE:
                joint_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, sensor.joint_name
                )
                if joint_id < 0:
                    raise ValueError(f"Unknown joint for brain: {sensor.joint_name!r}")
                self._angle_sensors.append((
                    slot,
                    int(model.jnt_qposadr[joint_id]),
                    sensor.index,
                    sensor.joint_type == "ball",
                ))
            elif sensor.kind == SENSOR_LIGHT:
                body_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, sensor.body_name
                )
                if body_id < 0:
                    raise ValueError(f"Unknown eye body for brain: {sensor.body_name!r}")
                self._light_sensors.append((
                    slot,
                    body_id,
                    LIGHT_CHANNELS.index(sensor.channel),
                    sensor.reflection_determinant,
                ))
            else:
                body_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, sensor.body_name
                )
                if body_id < 0:
                    raise ValueError(f"Unknown body for brain: {sensor.body_name!r}")
                self._contact_sensors[(body_id, sensor.face)] = slot
                start = int(model.body_geomadr[body_id])
                for geom_id in range(start, start + int(model.body_geomnum[body_id])):
                    self._contact_bodies[geom_id] = body_id
        self._contact_slots = list(self._contact_sensors.values())

    def step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Read sensors, run the brain steps, and write the effector controls."""
        signals = self.signals
        self._read_sensors(model, data)
        neurons = self.spec.neurons
        for _ in range(BRAIN_STEPS_PER_CONTROL_STEP):
            outputs = []
            for neuron, state in zip(neurons, self.states):
                (s0, w0), (s1, w1), (s2, w2) = neuron.inputs
                outputs.append(
                    evaluate_neuron(
                        neuron.function,
                        w0 if s0 < 0 else w0 * signals[s0],
                        w1 if s1 < 0 else w1 * signals[s1],
                        w2 if s2 < 0 else w2 * signals[s2],
                        state,
                        self.dt,
                    )
                )
            signals[: self.neuron_count] = outputs
        for effector, actuator_id in zip(self.spec.effectors, self.actuator_ids):
            value = (
                effector.weight
                if effector.slot < 0
                else effector.weight * signals[effector.slot]
            )
            data.ctrl[actuator_id] = _scale_unit_output(
                max(-1.0, min(1.0, clamp_signal(value))),
                effector.ctrlrange,
            )

    def _read_sensors(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        signals = self.signals
        for slot, qpos_adr, index, is_ball in self._angle_sensors:
            if is_ball:
                signals[slot] = _rotation_vector(data.qpos[qpos_adr:qpos_adr + 4])[index]
            else:
                signals[slot] = float(data.qpos[qpos_adr])
        if self._light_sensors:
            self._read_light_sensors(data)
        if not self._contact_slots:
            return
        for slot in self._contact_slots:
            signals[slot] = -1.0
        contacts = data.contact
        for index in range(data.ncon):
            for geom_id, direction in (
                (int(contacts.geom1[index]), 1.0),
                (int(contacts.geom2[index]), -1.0),
            ):
                body_id = self._contact_bodies.get(geom_id)
                if body_id is None:
                    continue
                # The contact normal points from geom1 to geom2, so the
                # outward direction of this geom's surface is +/- the normal.
                outward = direction * contacts.frame[index, :3]
                face = _contact_face(data.xmat[body_id].reshape(3, 3), outward)
                slot = self._contact_sensors.get((body_id, face))
                if slot is not None:
                    signals[slot] = 1.0


    def _read_light_sensors(self, data: mujoco.MjData) -> None:
        signals = self.signals
        if self.opponent_root_id is not None:
            source = data.subtree_com[self.opponent_root_id]
        elif self._light_source_id >= 0:
            source = data.site_xpos[self._light_source_id]
        else:
            for slot, *_ in self._light_sensors:
                signals[slot] = 0.0
            return
        readings: dict[int, tuple[float, float, float]] = {}
        for slot, body_id, channel, determinant in self._light_sensors:
            reading = readings.get(body_id)
            if reading is None:
                reading = eye_reading(
                    data.xpos[body_id],
                    data.xmat[body_id].reshape(3, 3),
                    source,
                    determinant,
                )
                readings[body_id] = reading
            signals[slot] = reading[channel]


def _contact_face(body_rotation: np.ndarray, outward: np.ndarray) -> str:
    """The body face (``+x`` ... ``-z``) a world-frame outward direction points at."""
    local = body_rotation.T @ outward
    axis = int(np.argmax(np.abs(local)))
    return ("+" if local[axis] >= 0.0 else "-") + "xyz"[axis]


def _rotation_vector(quaternion: np.ndarray) -> tuple[float, float, float]:
    """Axis-angle vector (radians) of a unit quaternion ``(w, x, y, z)``."""
    w, x, y, z = (float(value) for value in quaternion)
    sine = math.sqrt(x * x + y * y + z * z)
    if sine < 1e-12:
        return (0.0, 0.0, 0.0)
    if w < 0.0:
        w, x, y, z, = -w, -x, -y, -z
    angle = 2.0 * math.atan2(sine, w)
    scale = angle / sine
    return (x * scale, y * scale, z * scale)
