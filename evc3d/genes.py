from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Tuple, Union

from .brain_genes import BrainGene
from .constants import FACE_NORMALS


ATTACHMENT_FACES = ("+x", "-x", "+y", "-y", "+z", "-z")
SYMMETRY_PLANES = ("xy", "xz", "yz")
ARTICULATED_JOINT_TYPES = ("hinge", "slide", "ball")
CHILD_JOINT_TYPES = ("fixed", *ARTICULATED_JOINT_TYPES)
JOINT_TYPES = ("free", *CHILD_JOINT_TYPES)
BODY_SHAPES = ("box", "ellipsoid", "capsule", "cylinder")
ROUND_BODY_SHAPES = ("capsule", "cylinder")
# Part types. Only eyes sense light (see evc3d.light), and for now an eye is
# always a sphere and only eyes may be spheres. BODY_SHAPES stays the list body
# parts mutate among, so tasks without eyes keep their random choices.
BODY_PART = "body"
EYE_PART = "eye"
PART_TYPES = (BODY_PART, EYE_PART)
EYE_SHAPE = "sphere"
# Every eye is a sphere of this fixed radius in meters; its size never mutates.
EYE_RADIUS = 0.01
# Mesh shapes (evc3d.mesh) are body shapes too, but stay out of BODY_SHAPES:
# a run reaches at most one of them, only when it opts in (--mesh-shape).
# Mesh body shapes (geometry in evc3d.mesh, which needs numpy; genotype code
# imports it only when a mesh needs it, so plain genotypes stay numpy-free).
RADIAL_MESH = "radial_mesh"
HULL_MESH = "hull_mesh"
SUPERQUADRIC = "superquadric"
MESH_SHAPES = (RADIAL_MESH, HULL_MESH, SUPERQUADRIC)
RADIAL_VERTEX_COUNT = 42
MIN_RADIAL_RADIUS = 0.2
MAX_RADIAL_RADIUS = 1.0
MIN_HULL_POINTS = 4
MAX_HULL_POINTS = 32
# A hull whose points are this close to a plane (in unit-cube coordinates) is
# flat, and MuJoCo cannot build a solid from it.
MIN_HULL_THICKNESS = 0.05
SUPERQUADRIC_EXPONENT_RANGE = (0.1, 3.0)
SUPERQUADRIC_TAPER_LIMIT = 0.9
SUPERQUADRIC_BEND_LIMIT = 1.0
SUPERQUADRIC_TWIST_LIMIT = 180.0
# Default mesh genes: a polyhedron touching the size box, and the box itself.
DEFAULT_RADIAL_RADII = (1.0,) * RADIAL_VERTEX_COUNT
DEFAULT_HULL_POINTS = tuple(
    (x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)
)
ALL_SHAPES = (*BODY_SHAPES, EYE_SHAPE, *MESH_SHAPES)
MIN_BODY_SIZE = 0.01
MAX_BODY_SIZE = 1.0
CONTROL_MODES = ("neural", "sine", "graph")
IDENTITY_ORIENTATION = (0.0, 0.0, 0.0)
FACE_ALIGNED_ORIENTATIONS = {
    "+x": (0.0, 0.0, 0.0),
    "-x": (0.0, 0.0, 180.0),
    "+y": (0.0, 0.0, 90.0),
    "-y": (0.0, 0.0, -90.0),
    "+z": (0.0, -90.0, 0.0),
    "-z": (0.0, 90.0, 0.0),
}


def normalize_orientation(orientation: Tuple[float, float, float]) -> Tuple[float, float, float]:
    if len(orientation) != 3:
        raise ValueError("orientation must contain exactly three Euler angles")
    normalized = tuple(float(value) for value in orientation)
    if any(not math.isfinite(value) for value in normalized):
        raise ValueError("orientation angles must be finite")
    return normalized


def normalize_surface_uv(
    surface_uv: Tuple[float, float],
    field_name: str,
) -> Tuple[float, float]:
    if len(surface_uv) != 2:
        raise ValueError(f"{field_name} must contain exactly two coordinates")

    normalized = tuple(float(value) for value in surface_uv)
    if any(not math.isfinite(value) for value in normalized):
        raise ValueError(f"{field_name} coordinates must be finite")
    if any(value < -1.0 or value > 1.0 for value in normalized):
        raise ValueError(f"{field_name} coordinates must be between -1 and 1")
    return normalized


def normalize_size(
    size: Tuple[float, float, float],
    shape: str,
) -> Tuple[float, float, float]:
    if len(size) != 3:
        raise ValueError("size must contain exactly three dimensions")
    normalized = tuple(float(value) for value in size)
    if any(not math.isfinite(value) for value in normalized):
        raise ValueError("size dimensions must be finite")
    if any(value <= 0.0 for value in normalized):
        raise ValueError("size dimensions must be greater than zero")
    if shape in ROUND_BODY_SHAPES:
        radius = min(normalized[1], normalized[2])
        normalized = (normalized[0], radius, radius)
    elif shape == EYE_SHAPE:
        # Eyes have one fixed size (EYE_RADIUS), whatever size was given.
        normalized = (EYE_RADIUS,) * 3
    return normalized


def normalize_numeric_vector(
    values: Tuple[float, ...],
    field_name: str,
) -> Tuple[float, ...]:
    normalized = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in normalized):
        raise ValueError(f"{field_name} values must be finite")
    return normalized


def normalize_numeric_matrix(
    values: Tuple[Tuple[float, ...], ...],
    field_name: str,
) -> Tuple[Tuple[float, ...], ...]:
    return tuple(
        normalize_numeric_vector(tuple(row), f"{field_name} row")
        for row in values
    )


def wrap_degrees(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


def euler_degrees_to_matrix(
    orientation: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], ...]:
    roll, pitch, yaw = (math.radians(angle) for angle in orientation)
    cx, sx = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(yaw), math.sin(yaw)
    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )


def child_orientation_dot(parent_face: str, orientation: Tuple[float, float, float]) -> float:
    normal = FACE_NORMALS[parent_face]
    rotation = euler_degrees_to_matrix(orientation)
    rotated_child_x_axis = (rotation[0][0], rotation[1][0], rotation[2][0])
    return sum(
        axis_component * normal_component
        for axis_component, normal_component in zip(rotated_child_x_axis, normal)
    )


def child_orientation_is_valid(
    parent_face: str,
    orientation: Tuple[float, float, float],
) -> bool:
    return child_orientation_dot(parent_face, orientation) > 1e-12


def orientation_for_parent_face(parent_face: str) -> Tuple[float, float, float]:
    return FACE_ALIGNED_ORIENTATIONS[parent_face]


@dataclass
class ConnectionGene:
    child: str
    axis: Tuple[float, float, float]
    name: str = ""
    parent_face: str = "+x"
    surface_uv: Tuple[float, float] = (0.0, 0.0)
    child_surface_uv: Tuple[float, float] = (0.0, 0.0)
    symmetry: Tuple[str, ...] = ()
    scale: float = 1.0
    terminal_only: bool = False
    motor_enabled: bool = True
    motor_gear: float = 100.0
    ctrlrange: Tuple[float, float] = (-1.0, 1.0)
    control_amp: float = 0.1
    # Sine mode only. Dimensionless multiplier on Genotype.global_control_freq,
    # not a frequency: the joint's angular frequency is
    # global_control_freq * control_freq, in rad/s. Mutation snaps it to
    # GenotypeMutationMixin.HARMONIC_CONTROL_FREQS.
    control_freq: float = 10
    control_phase: float = 0.0
    control_phase_depth_scale: float = 0.0
    control_phase_order_scale: float = 0.0
    neural_w1: Tuple[Tuple[float, ...], ...] = ()
    neural_b1: Tuple[float, ...] = ()
    neural_w2: Tuple[Tuple[float, ...], ...] = ()
    neural_b2: Tuple[float, ...] = ()
    neural_output_axes: Tuple[Tuple[float, float, float], ...] = ()
    orientation: Tuple[float, float, float] = IDENTITY_ORIENTATION
    # Neural mode only: first-layer weights for the eyes' light signals,
    # hidden_size rows of 3 columns per eye (evc3d.light), nearest eye first
    # for each joint (see control.NeuralRuntime). Missing columns read as
    # zero, so an eye the weights do not cover yet is ignored until mutation
    # grows them.
    neural_eye_w1: Tuple[Tuple[float, ...], ...] = ()

    def __post_init__(self):
        if self.parent_face not in ATTACHMENT_FACES:
            valid_faces = ", ".join(ATTACHMENT_FACES)
            raise ValueError(
                f"Unknown parent face {self.parent_face!r}; expected one of "
                f"{valid_faces}"
            )
        self.orientation = normalize_orientation(self.orientation)
        if not child_orientation_is_valid(self.parent_face, self.orientation):
            raise ValueError(
                "connection orientation must rotate the child local +X axis "
                "within 90 degrees of the parent attachment surface normal"
            )
        self.surface_uv = normalize_surface_uv(self.surface_uv, "surface_uv")
        self.child_surface_uv = normalize_surface_uv(
            self.child_surface_uv,
            "child_surface_uv",
        )
        self.neural_w1 = normalize_numeric_matrix(self.neural_w1, "neural_w1")
        self.neural_b1 = normalize_numeric_vector(self.neural_b1, "neural_b1")
        self.neural_w2 = normalize_numeric_matrix(self.neural_w2, "neural_w2")
        self.neural_b2 = normalize_numeric_vector(self.neural_b2, "neural_b2")
        self.neural_eye_w1 = normalize_numeric_matrix(self.neural_eye_w1, "neural_eye_w1")
        if len({len(row) for row in self.neural_eye_w1}) > 1:
            raise ValueError("neural_eye_w1 rows must all have the same length")
        self.neural_output_axes = normalize_numeric_matrix(
            self.neural_output_axes,
            "neural_output_axes",
        )
        if any(len(axis) != 3 for axis in self.neural_output_axes):
            raise ValueError("neural_output_axes rows must contain exactly 3 values")

        unknown_planes = set(self.symmetry) - set(SYMMETRY_PLANES)
        if unknown_planes:
            valid_planes = ", ".join(SYMMETRY_PLANES)
            unknown = ", ".join(sorted(unknown_planes))
            raise ValueError(
                f"Unknown symmetry plane(s) {unknown}; expected any subset of "
                f"{valid_planes}"
            )
        if len(set(self.symmetry)) != len(self.symmetry):
            raise ValueError("symmetry planes must not contain duplicates")
        self.symmetry = tuple(
            plane for plane in SYMMETRY_PLANES if plane in self.symmetry
        )
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("scale must be finite and greater than zero")

    def phase_for(self, depth: int, order: int) -> float:
        return (
            self.control_phase
            + self.control_phase_depth_scale * (depth - 1)
            + self.control_phase_order_scale * order
        )


def _finite_tuple(values, field_name: str) -> Tuple[float, ...]:
    normalized = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in normalized):
        raise ValueError(f"{field_name} values must be finite")
    return normalized


def _check_range(values, low: float, high: float, field_name: str) -> None:
    if any(value < low - 1e-12 or value > high + 1e-12 for value in values):
        raise ValueError(f"{field_name} values must be between {low:g} and {high:g}")


@dataclass
class RadialMeshGene:
    """``radial_mesh`` shape: one radius per icosphere vertex (evc3d.mesh),
    as the fraction of the way from the center to the size box."""

    radii: Tuple[float, ...] = DEFAULT_RADIAL_RADII

    def __post_init__(self):
        self.radii = _finite_tuple(self.radii, "radii")
        if len(self.radii) != RADIAL_VERTEX_COUNT:
            raise ValueError(f"radii must contain exactly {RADIAL_VERTEX_COUNT} values")
        _check_range(self.radii, MIN_RADIAL_RADIUS, MAX_RADIAL_RADIUS, "radii")


@dataclass
class HullMeshGene:
    """``hull_mesh`` shape: the convex hull of points in the unit cube."""

    points: Tuple[Tuple[float, float, float], ...] = DEFAULT_HULL_POINTS

    def __post_init__(self):
        self.points = tuple(_finite_tuple(point, "points") for point in self.points)
        if any(len(point) != 3 for point in self.points):
            raise ValueError("each hull point must have exactly 3 coordinates")
        if not MIN_HULL_POINTS <= len(self.points) <= MAX_HULL_POINTS:
            raise ValueError(
                f"a hull mesh needs {MIN_HULL_POINTS} to {MAX_HULL_POINTS} points"
            )
        for point in self.points:
            _check_range(point, -1.0, 1.0, "points")
        from .mesh import hull_thickness

        if hull_thickness(self.points) < MIN_HULL_THICKNESS:
            raise ValueError("hull points are (nearly) flat; they must span a solid")


@dataclass
class SuperquadricGene:
    """``superquadric`` shape (evc3d.mesh): polar axis along local x."""

    exponents: Tuple[float, float] = (1.0, 1.0)
    taper: Tuple[float, float] = (0.0, 0.0)
    bend: float = 0.0
    twist: float = 0.0

    def __post_init__(self):
        self.exponents = _finite_tuple(self.exponents, "exponents")
        self.taper = _finite_tuple(self.taper, "taper")
        if len(self.exponents) != 2 or len(self.taper) != 2:
            raise ValueError("exponents and taper must contain exactly two values")
        _check_range(self.exponents, *SUPERQUADRIC_EXPONENT_RANGE, "exponents")
        _check_range(self.taper, -SUPERQUADRIC_TAPER_LIMIT, SUPERQUADRIC_TAPER_LIMIT, "taper")
        (self.bend,) = _finite_tuple((self.bend,), "bend")
        (self.twist,) = _finite_tuple((self.twist,), "twist")
        _check_range((self.bend,), -SUPERQUADRIC_BEND_LIMIT, SUPERQUADRIC_BEND_LIMIT, "bend")
        _check_range((self.twist,), -SUPERQUADRIC_TWIST_LIMIT, SUPERQUADRIC_TWIST_LIMIT, "twist")


MeshGene = Union[RadialMeshGene, HullMeshGene, SuperquadricGene]
MESH_GENE_TYPES = {
    RADIAL_MESH: RadialMeshGene,
    HULL_MESH: HullMeshGene,
    SUPERQUADRIC: SuperquadricGene,
}


def mesh_gene_for_primitive(
    mesh_shape: str,
    primitive_shape: str,
    size: Tuple[float, float, float],
) -> MeshGene:
    """A ``mesh_shape`` gene that looks like ``primitive_shape`` of ``size``."""
    from . import mesh as mesh_geometry

    if mesh_shape == RADIAL_MESH:
        return RadialMeshGene(mesh_geometry.radial_radii_for_primitive(primitive_shape, size))
    if mesh_shape == HULL_MESH:
        return HullMeshGene(mesh_geometry.hull_points_for_primitive(primitive_shape, size))
    if mesh_shape == SUPERQUADRIC:
        return SuperquadricGene(
            exponents=mesh_geometry.SUPERQUADRIC_EXPONENTS_FOR_PRIMITIVE[primitive_shape]
        )
    raise ValueError(f"Not a mesh shape: {mesh_shape!r}")


@dataclass
class NodeGene:
    name: str
    size: Tuple[float, float, float]
    joint_type: str = "hinge"
    recursive_limit: int = 1
    child_connections: List[str] = field(default_factory=list)
    orientation: Tuple[float, float, float] = IDENTITY_ORIENTATION
    shape: str = "box"
    # Graph control mode only: this part's local neurons and joint effectors.
    brain: BrainGene = field(default_factory=BrainGene)
    # "body" or "eye". Eyes sense light, must be spheres (EYE_SHAPE), always
    # have radius EYE_RADIUS, attach rigidly (joint_type "fixed"), and are
    # leaves (no child connections). A 0.01 m eye with its own joint gets huge
    # drag accelerations and makes the simulation numerically unstable.
    part: str = BODY_PART
    # Mesh shapes only (shape in MESH_SHAPES): the shape inside the unit cube,
    # stretched to ``size``. Omitted in JSON for a mesh shape, it defaults to
    # the gene type's default (a boxy radial mesh, the cube's corners, or an
    # ellipsoid-like superquadric).
    mesh: Optional[MeshGene] = None

    def __post_init__(self):
        if isinstance(self.brain, dict):
            self.brain = BrainGene(**self.brain)
        if self.shape in MESH_SHAPES:
            gene_type = MESH_GENE_TYPES[self.shape]
            if self.mesh is None:
                self.mesh = gene_type()
            elif isinstance(self.mesh, dict):
                self.mesh = gene_type(**self.mesh)
            elif not isinstance(self.mesh, gene_type):
                raise ValueError(
                    f"A {self.shape!r} node needs a {gene_type.__name__}, "
                    f"not {type(self.mesh).__name__}"
                )
        elif self.mesh is not None:
            raise ValueError(f"Only mesh shapes have a mesh gene, not {self.shape!r}")
        if self.part not in PART_TYPES:
            raise ValueError(
                f"Unknown part type {self.part!r}; expected one of "
                f"{', '.join(PART_TYPES)}"
            )
        if self.shape not in ALL_SHAPES:
            valid_shapes = ", ".join(ALL_SHAPES)
            raise ValueError(
                f"Unknown body shape {self.shape!r}; expected one of "
                f"{valid_shapes}"
            )
        if (self.part == EYE_PART) != (self.shape == EYE_SHAPE):
            raise ValueError(
                f"An eye part must have shape {EYE_SHAPE!r}, and only eyes may; "
                f"got part {self.part!r} with shape {self.shape!r}"
            )
        if self.part == EYE_PART and self.joint_type != "fixed":
            raise ValueError(
                f"An eye must attach with joint_type 'fixed', not {self.joint_type!r}"
            )
        if self.part == EYE_PART and self.child_connections:
            raise ValueError("An eye cannot have child connections")
        self.size = normalize_size(self.size, self.shape)
        self.orientation = normalize_orientation(self.orientation)
        if self.joint_type not in JOINT_TYPES:
            valid_types = ", ".join(JOINT_TYPES)
            raise ValueError(
                f"Unknown joint type {self.joint_type!r}; expected one of "
                f"{valid_types}"
            )
