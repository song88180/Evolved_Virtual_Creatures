"""Controller specifications without the MuJoCo runtime.

Controller sizes, the ``ActuatorController`` record built by
``PhenotypeBuilder``, and neural-weight helpers. Genotype loading and mutation
use this module, so they do not import MuJoCo; ``evc3d.control`` applies
these controllers to a running simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


NEURAL_HIDDEN_SIZE = 16
# The last input of every network is the global oscillator,
# ``sin(Genotype.global_control_freq * time)``, shared by all joints.
NEURAL_INPUT_DIMS = {
    "hinge": 13,
    "slide": 13,
    "ball": 18,
}
NEURAL_OUTPUT_DIMS = {
    "hinge": 1,
    "slide": 1,
    "ball": 3,
}
BALL_NEURAL_AXES = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


# Optional neural-network features, chosen per genotype (``Genotype.neural_features``).
# Input features append columns after the base observation, in this order:
#   cos         cos(oscillator), pairs with the base sin(oscillator) input
#   parent_angle  angle of the nearest articulated ancestor joint
#   contact     1 when the joint's child body touches the world (floor)
#   prev_output the joint's previous motor outputs (1 or 3 values)
#   recurrent   the previous hidden-layer activations (hidden_size values)
# Value features keep the input size but change how it is computed:
#   norm        squash velocities with tanh(v / scale) so they stay near unit range
#   local       express root up/velocities in the root body's frame, not the world's
#   smooth      low-pass the motor outputs (needs state, so it is a stateful feature)
NEURAL_INPUT_FEATURES = ("cos", "parent_angle", "contact", "prev_output", "recurrent")
NEURAL_VALUE_FEATURES = ("norm", "local", "smooth")
NEURAL_STATEFUL_FEATURES = ("prev_output", "recurrent", "smooth")
OUTPUT_SMOOTHING = 0.3  # smooth feature: output += OUTPUT_SMOOTHING * (target - output)


@dataclass(frozen=True)
class NeuralSpec:
    """Shape of every joint network in a genotype: hidden size and optional features.

    The default is the original layout (16 hidden units, no extra features), so
    older genotypes keep their weights and behaviour.
    """

    features: tuple[str, ...] = ()
    hidden_size: int = NEURAL_HIDDEN_SIZE

    def __post_init__(self):
        features = tuple(self.features)
        unknown = [f for f in features if f not in NEURAL_INPUT_FEATURES + NEURAL_VALUE_FEATURES]
        if unknown:
            valid = ", ".join(NEURAL_INPUT_FEATURES + NEURAL_VALUE_FEATURES)
            raise ValueError(f"Unknown neural feature(s) {unknown}; expected from: {valid}")
        if len(set(features)) != len(features):
            raise ValueError("neural features must not repeat")
        ordered = tuple(
            f for f in NEURAL_INPUT_FEATURES + NEURAL_VALUE_FEATURES if f in features
        )
        object.__setattr__(self, "features", ordered)
        if isinstance(self.hidden_size, bool) or not isinstance(self.hidden_size, int) \
                or self.hidden_size < 1:
            raise ValueError("neural hidden_size must be a positive integer")

    def has(self, feature: str) -> bool:
        return feature in self.features

    @property
    def stateful(self) -> bool:
        """True when the network needs per-episode state (see ``NeuralRuntime``)."""
        return any(f in self.features for f in NEURAL_STATEFUL_FEATURES)

    def input_dim(self, joint_type: str) -> int:
        extra = 0
        for feature in NEURAL_INPUT_FEATURES:
            if feature not in self.features:
                continue
            if feature == "prev_output":
                extra += NEURAL_OUTPUT_DIMS[joint_type]
            elif feature == "recurrent":
                extra += self.hidden_size
            else:
                extra += 1
        return NEURAL_INPUT_DIMS[joint_type] + extra

    def extra_dim_per_joint_type(self) -> bool:
        """True when the extra input block differs in size between joint types."""
        return "prev_output" in self.features


@dataclass(frozen=True)
class EyeSpec:
    """One generated eye: its MuJoCo body and the sign that mirrors its readings.

    ``reflection_determinant`` is -1 for an eye built through an odd number of
    symmetry reflections, else 1 (see ``evc3d.light``).
    """

    body_name: str
    reflection_determinant: float = 1.0


@dataclass
class ActuatorController:
    motor_names: tuple[str, ...]
    joint_name: str
    joint_type: str
    control_mode: str
    ctrlranges: tuple[tuple[float, float], ...]
    neural_w1: tuple[tuple[float, ...], ...] = ()
    neural_b1: tuple[float, ...] = ()
    neural_w2: tuple[tuple[float, ...], ...] = ()
    neural_b2: tuple[float, ...] = ()
    amp: float = 0.0
    freq: float = 0.0  # sine angular frequency in rad/s (divide by 2*pi for Hz)
    phase: float = 0.0
    oscillator_freq: float = 0.0  # neural mode: global oscillator rad/s
    neural_spec: NeuralSpec | None = None  # None means the original layout
    # Neural mode: first-layer weights for the eyes' light signals (see
    # ConnectionGene.neural_eye_w1); empty when the joint ignores the eyes.
    neural_eye_w1: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self):
        if self.neural_spec is None:
            self.neural_spec = NeuralSpec()


def zero_neural_parameters(
    joint_type: str,
    spec: NeuralSpec | None = None,
) -> tuple[
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
]:
    spec = spec or NeuralSpec()
    input_dim = spec.input_dim(joint_type)
    output_dim = NEURAL_OUTPUT_DIMS[joint_type]
    hidden = spec.hidden_size
    return (
        tuple((0.0,) * input_dim for _ in range(hidden)),
        (0.0,) * hidden,
        tuple((0.0,) * hidden for _ in range(output_dim)),
        (0.0,) * output_dim,
    )


def normalized_neural_parameters(
    joint_type: str,
    neural_w1: Sequence[Sequence[float]],
    neural_b1: Sequence[float],
    neural_w2: Sequence[Sequence[float]],
    neural_b2: Sequence[float],
    spec: NeuralSpec | None = None,
) -> tuple[
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
]:
    spec = spec or NeuralSpec()
    if not neural_w1 and not neural_b1 and not neural_w2 and not neural_b2:
        return zero_neural_parameters(joint_type, spec)

    input_dim = spec.input_dim(joint_type)
    output_dim = NEURAL_OUTPUT_DIMS[joint_type]
    hidden = spec.hidden_size
    if not spec.features:
        neural_w1 = pad_legacy_neural_w1(joint_type, neural_w1)
    w1 = _normalize_matrix(neural_w1, hidden, input_dim, "neural_w1")
    b1 = _normalize_vector(neural_b1, hidden, "neural_b1")
    w2 = _normalize_matrix(neural_w2, output_dim, hidden, "neural_w2")
    b2 = _normalize_vector(neural_b2, output_dim, "neural_b2")
    return w1, b1, w2, b2


def pad_legacy_neural_w1(
    joint_type: str,
    neural_w1: Sequence[Sequence[float]],
) -> Sequence[Sequence[float]]:
    """Append a zero oscillator column to first-layer rows that predate it."""
    legacy_width = NEURAL_INPUT_DIMS[joint_type] - 1
    if neural_w1 and all(len(row) == legacy_width for row in neural_w1):
        return tuple((*row, 0.0) for row in neural_w1)
    return neural_w1


def _normalize_matrix(
    matrix: Sequence[Sequence[float]],
    rows: int,
    columns: int,
    field_name: str,
) -> tuple[tuple[float, ...], ...]:
    if len(matrix) != rows:
        raise ValueError(f"{field_name} must contain {rows} rows")
    normalized = tuple(
        _normalize_vector(row, columns, f"{field_name} row")
        for row in matrix
    )
    return normalized


def _normalize_vector(
    vector: Sequence[float],
    length: int,
    field_name: str,
) -> tuple[float, ...]:
    if len(vector) != length:
        raise ValueError(f"{field_name} must contain {length} values")
    normalized = tuple(float(value) for value in vector)
    if any(not math.isfinite(value) for value in normalized):
        raise ValueError(f"{field_name} values must be finite")
    return normalized


# -----------------------------
# Graph brain (compiled form)
# -----------------------------
#
# ``brain_compile.compile_brain`` flattens the nested genotype brain into a
# ``BrainSpec``. All signals live in one vector: slots ``0..len(neurons)-1``
# are neuron outputs and the following slots are sensors. An input slot of
# ``-1`` means "constant": the input's value is its weight.


@dataclass(frozen=True)
class SensorSpec:
    kind: str  # "angle", "contact" or "light"
    joint_name: str = ""  # angle sensors
    joint_type: str = ""
    index: int = 0  # angle sensors: joint degree of freedom
    body_name: str = ""  # contact and light sensors
    face: str = ""
    channel: str = ""  # light sensors: "light", "lightaz" or "lightel"
    reflection_determinant: float = 1.0  # light sensors (see EyeSpec)


@dataclass(frozen=True)
class NeuronSpec:
    function: str
    inputs: tuple[tuple[int, float], ...]  # (slot or -1, weight), 3 entries


@dataclass(frozen=True)
class EffectorSpec:
    motor_name: str
    slot: int
    weight: float
    ctrlrange: tuple[float, float]


@dataclass(frozen=True)
class BrainSpec:
    neurons: tuple[NeuronSpec, ...] = ()
    sensors: tuple[SensorSpec, ...] = ()
    effectors: tuple[EffectorSpec, ...] = ()
