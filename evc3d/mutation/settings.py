"""Mutation tuning constants shared by all mutation mixins."""

from __future__ import annotations

from typing import ClassVar, Tuple


class MutationSettings:
    """Class-level mutation constants (standard deviations, harmonics, field lists)."""

    MUTATION_STD_FRACTION: ClassVar[float] = 0.05
    MIN_SIZE_MUTATION_STD: ClassVar[float] = 0.01
    MIN_AXIS_MUTATION_STD: ClassVar[float] = 0.01
    MIN_INTEGER_MUTATION_STD: ClassVar[float] = 1.0
    MIN_SURFACE_COORD_MUTATION_STD: ClassVar[float] = 0.05
    MIN_SCALE_MUTATION_STD: ClassVar[float] = 0.01
    MIN_MOTOR_GEAR_MUTATION_STD: ClassVar[float] = 0.1
    MIN_CTRLRANGE_MUTATION_STD: ClassVar[float] = 0.01
    MIN_CONTROL_AMP_MUTATION_STD: ClassVar[float] = 0.01
    MIN_GLOBAL_CONTROL_FREQ_MUTATION_STD: ClassVar[float] = 0.01
    MIN_PHASE_MUTATION_STD: ClassVar[float] = 0.05
    # Mesh body parts (evc3d.mutation.mesh). Each mesh part gets this many
    # entries in the mutable-parameter pool, as many as its size gene.
    MESH_MUTATION_PATHS: ClassVar[int] = 3
    # Radial meshes: operator weights (nudge, bulge, smooth, jitter); radii are
    # fractions of the size box.
    RADIAL_MESH_OPERATOR_WEIGHTS: ClassVar[Tuple[float, ...]] = (0.3, 0.4, 0.15, 0.15)
    RADIAL_NUDGE_STD: ClassVar[float] = 0.15
    RADIAL_BULGE_STD: ClassVar[float] = 0.25
    RADIAL_BULGE_WIDTH_RANGE: ClassVar[Tuple[float, float]] = (0.3, 0.9)  # radians
    RADIAL_SMOOTH_BLEND: ClassVar[float] = 0.5
    RADIAL_JITTER_STD: ClassVar[float] = 0.05
    # Hull meshes: operator weights (move, add, remove), point steps in the
    # unit cube, and tries before giving up on a step that flattens the hull.
    HULL_MESH_OPERATOR_WEIGHTS: ClassVar[Tuple[float, ...]] = (0.6, 0.2, 0.2)
    HULL_MOVE_STD: ClassVar[float] = 0.2
    HULL_ADD_STD: ClassVar[float] = 0.3
    HULL_MESH_ATTEMPTS: ClassVar[int] = 10
    # Superquadrics: exponents mutate multiplicatively (log-normal).
    SUPERQUADRIC_EXPONENT_LOG_STD: ClassVar[float] = 0.3
    SUPERQUADRIC_TAPER_STD: ClassVar[float] = 0.2
    SUPERQUADRIC_BEND_STD: ClassVar[float] = 0.2
    SUPERQUADRIC_TWIST_STD: ClassVar[float] = 30.0
    # Smallest neural weight mutation step. 1.0 gave the best results among 0.05,
    # 0.2, 0.5 and 1.0 (walking, 10 seeds each): at 0.05 evolved weights stayed too
    # small to move the creature. Initialization below stays at 0.05.
    MIN_NEURAL_WEIGHT_MUTATION_STD: ClassVar[float] = 1.0
    NEURAL_INITIALIZATION_STD: ClassVar[float] = 0.05
    # Graph brain: weight mutation floor, chance a weight mutation negates it,
    # chance a re-pointed input becomes a constant, and the angular frequency
    # range (rad/s) of freshly created oscillators.
    MIN_BRAIN_WEIGHT_MUTATION_STD: ClassVar[float] = 0.05
    BRAIN_NEGATE_PROBABILITY: ClassVar[float] = 0.1
    BRAIN_CONSTANT_PROBABILITY: ClassVar[float] = 0.15
    # Chance a re-pointed input reads an eye's light signal, when eyes exist.
    BRAIN_EYE_SOURCE_PROBABILITY: ClassVar[float] = 0.3
    BRAIN_OSCILLATOR_FREQ_RANGE: ClassVar[Tuple[float, float]] = (2.0, 14.0)
    HARMONIC_CONTROL_FREQS: ClassVar[Tuple[float, ...]] = (
        0.5,
        1.0,
        2.0,
        3.0,
        4.0,
    )
    MIN_ORIENTATION_MUTATION_STD: ClassVar[float] = 5.0
    MIN_POSITIVE_VALUE: ClassVar[float] = 1e-6
    DEFAULT_TOPOLOGY_MUTATION_RATE_MIN: ClassVar[float] = 0.05
    TOPOLOGY_MUTATION_PARAMETER_TYPES: ClassVar[frozenset[str]] = frozenset(
        {
            "connection_addition",
            "connection_new_node_addition",
            "fresh_node_connection_addition",
            "connection_origin",
            "connection_destination",
            "connection_type",
            "connection_replacement",
            "connection_origin_node_replacement",
            "connection_destination_node_replacement",
            "connection_removal",
        }
    )
    # Every mutable ConnectionGene field. The order matters: random choices
    # index into it, so reordering would change seeded evolution results.
    # _mutation_spec() must define how each one mutates.
    CONNECTION_MUTABLE_FIELDS: ClassVar[Tuple[str, ...]] = (
        "parent_face",
        "surface_uv",
        "child_surface_uv",
        "orientation",
        "symmetry",
        "axis",
        "scale",
        "terminal_only",
        "motor_enabled",
        "motor_gear",
        "ctrlrange",
        "control_amp",
        "control_freq",
        "control_phase",
        "control_phase_depth_scale",
        "control_phase_order_scale",
    )
    # Connection fields read only by the sine controller; not mutated in neural mode.
    SINE_CONTROL_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "control_amp",
            "control_freq",
            "control_phase",
            "control_phase_depth_scale",
            "control_phase_order_scale",
        }
    )
    # Eye evolution (only when mutation(allow_eye_mutation=True)): chance a
    # fresh random node is an eye, and the most eyes neural networks read
    # (each eye adds 3 inputs per hidden unit to every joint network).
    EYE_FRESH_NODE_PROBABILITY: ClassVar[float] = 0.2
    MAX_NEURAL_EYES: ClassVar[int] = 8
    NEW_CHILD_SIZE_MIN_SCALE: ClassVar[float] = 0.1
    NEW_CHILD_SIZE_MAX_SCALE: ClassVar[float] = 1.9
