"""Mesh body-part geometry (numpy only, MuJoCo-free).

A mesh body part keeps the node's ``size`` gene: its mesh gene describes a
shape inside the unit cube [-1, 1]^3, and the phenotype stretches that cube
to the half-extents ``size``. Three mesh kinds exist, each its own body shape:

``radial_mesh``
    A fixed 42-vertex icosphere. Vertex i lies on the ray from the center
    through direction i, at fraction ``radii[i]`` of the way to the cube
    surface, so all radii 1 is a polyhedron touching the cube and the shape
    is always star-shaped around the center.
``hull_mesh``
    The convex hull of 4 to ``MAX_HULL_POINTS`` free points in the cube.
``superquadric``
    A superquadric with its polar axis along local x (the axis a child part
    grows along), then tapered, twisted and bent, then stretched to fill the
    cube exactly.

MuJoCo collides every mesh as its convex hull and, with ``inertia="convex"``,
takes mass from the hull too; the visual mesh may be non-convex.

The functions here take genes duck-typed (any object with the gene's
fields). The mesh constants live in ``evc3d.genes``, which imports this module
only when it needs geometry, so genotypes without meshes never load numpy.
"""

from __future__ import annotations

from functools import lru_cache
import itertools
import math
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from .genes import (
    HULL_MESH,
    MAX_RADIAL_RADIUS,
    MIN_HULL_POINTS,
    MIN_RADIAL_RADIUS,
    RADIAL_MESH,
    RADIAL_VERTEX_COUNT,
    SUPERQUADRIC,
)


SUPERQUADRIC_RINGS = 10
SUPERQUADRIC_SEGMENTS = 16

_GOLDEN = (1.0 + math.sqrt(5.0)) / 2.0


@lru_cache(maxsize=None)
def _icosphere() -> Tuple[np.ndarray, np.ndarray]:
    vertices = [
        (-1, _GOLDEN, 0), (1, _GOLDEN, 0), (-1, -_GOLDEN, 0), (1, -_GOLDEN, 0),
        (0, -1, _GOLDEN), (0, 1, _GOLDEN), (0, -1, -_GOLDEN), (0, 1, -_GOLDEN),
        (_GOLDEN, 0, -1), (_GOLDEN, 0, 1), (-_GOLDEN, 0, -1), (-_GOLDEN, 0, 1),
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    vertices = [np.asarray(v, dtype=float) / np.linalg.norm(v) for v in vertices]
    midpoints = {}

    def midpoint(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in midpoints:
            point = vertices[a] + vertices[b]
            vertices.append(point / np.linalg.norm(point))
            midpoints[key] = len(vertices) - 1
        return midpoints[key]

    subdivided = []
    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        subdivided += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    directions = np.asarray(vertices)
    directions.setflags(write=False)
    face_array = np.asarray(subdivided, dtype=int)
    face_array.setflags(write=False)
    return directions, face_array


def radial_directions() -> np.ndarray:
    """Unit directions of the radial mesh's 42 vertices, fixed order."""
    return _icosphere()[0]


def radial_faces() -> np.ndarray:
    """The radial mesh's 80 triangles (outward winding)."""
    return _icosphere()[1]


@lru_cache(maxsize=None)
def _radial_cube_points() -> np.ndarray:
    directions = radial_directions()
    points = directions / np.max(np.abs(directions), axis=1, keepdims=True)
    points.setflags(write=False)
    return points


@lru_cache(maxsize=None)
def radial_neighbors() -> Tuple[Tuple[int, ...], ...]:
    """For each radial vertex, the vertices it shares an edge with."""
    neighbors = [set() for _ in range(RADIAL_VERTEX_COUNT)]
    for face in radial_faces():
        for a, b in itertools.permutations(face, 2):
            neighbors[a].add(int(b))
    return tuple(tuple(sorted(group)) for group in neighbors)


def radial_vertices(radii: Sequence[float]) -> np.ndarray:
    return _radial_cube_points() * np.asarray(radii, dtype=float)[:, None]


def _signed_power(values: np.ndarray, exponent: float) -> np.ndarray:
    return np.sign(values) * np.abs(values) ** exponent


@lru_cache(maxsize=None)
def superquadric_faces() -> np.ndarray:
    rings, segments = SUPERQUADRIC_RINGS - 1, SUPERQUADRIC_SEGMENTS
    south, north = 0, 1 + rings * segments

    def index(ring: int, segment: int) -> int:
        return 1 + ring * segments + segment % segments

    faces = []
    for segment in range(segments):
        faces.append((south, index(0, segment + 1), index(0, segment)))
        faces.append((north, index(rings - 1, segment), index(rings - 1, segment + 1)))
    for ring in range(rings - 1):
        for segment in range(segments):
            a, b = index(ring, segment), index(ring, segment + 1)
            c, d = index(ring + 1, segment + 1), index(ring + 1, segment)
            faces += [(a, b, c), (a, c, d)]
    array = np.asarray(faces, dtype=int)
    array.setflags(write=False)
    return array


def superquadric_vertices(gene) -> np.ndarray:
    e1, e2 = gene.exponents
    eta = -math.pi / 2 + math.pi * np.arange(1, SUPERQUADRIC_RINGS) / SUPERQUADRIC_RINGS
    omega = 2.0 * math.pi * np.arange(SUPERQUADRIC_SEGMENTS) / SUPERQUADRIC_SEGMENTS
    eta_grid, omega_grid = np.meshgrid(eta, omega, indexing="ij")
    ring_radius = _signed_power(np.cos(eta_grid), e1)
    body = np.stack(
        (
            _signed_power(np.sin(eta_grid), e1),
            ring_radius * _signed_power(np.cos(omega_grid), e2),
            ring_radius * _signed_power(np.sin(omega_grid), e2),
        ),
        axis=-1,
    ).reshape(-1, 3)
    points = np.vstack(((-1.0, 0.0, 0.0), body, (1.0, 0.0, 0.0)))

    x = points[:, 0]
    for axis, taper in zip((1, 2), gene.taper):
        # Positive taper narrows the +x end, negative the -x end, to 1 - |taper|.
        if taper >= 0.0:
            points[:, axis] *= 1.0 - taper * (1.0 + x) / 2.0
        else:
            points[:, axis] *= 1.0 + taper * (1.0 - x) / 2.0
    angle = np.radians(gene.twist) * x
    y, z = points[:, 1].copy(), points[:, 2].copy()
    points[:, 1] = np.cos(angle) * y - np.sin(angle) * z
    points[:, 2] = np.sin(angle) * y + np.cos(angle) * z
    points[:, 1] += gene.bend * (1.0 - x * x)
    return _fill_unit_cube(points)


def _fill_unit_cube(points: np.ndarray) -> np.ndarray:
    low, high = points.min(axis=0), points.max(axis=0)
    half = np.maximum((high - low) / 2.0, 1e-9)
    return (points - (high + low) / 2.0) / half


def hull_thickness(points: Sequence[Sequence[float]]) -> float:
    """The smallest spread of the points along any direction (0 when flat)."""
    array = np.asarray(points, dtype=float)
    if len(array) < MIN_HULL_POINTS:
        return 0.0
    singular = np.linalg.svd(array - array.mean(axis=0), compute_uv=False)
    return float(singular[-1] / math.sqrt(len(array)))


def hull_faces(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Triangles on the convex hull of ``points`` (brute force, small inputs).

    Coplanar hull facets come back as several overlapping triangles, which
    is fine for ray casting; MuJoCo builds the real hull for simulation.
    """
    array = np.asarray(points, dtype=float)
    triples = np.asarray(list(itertools.combinations(range(len(array)), 3)))
    a, b, c = array[triples[:, 0]], array[triples[:, 1]], array[triples[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-9
    triples, a, normals = triples[keep], a[keep], normals[keep] / lengths[keep, None]
    side = np.einsum("tpk,tk->tp", array[None, :, :] - a[:, None, :], normals)
    above = (side > 1e-9).any(axis=1)
    below = (side < -1e-9).any(axis=1)
    on_hull = above != below
    triples = triples[on_hull]
    # Wind each triangle so its normal points away from the other points.
    flip = above[on_hull]
    triples[flip] = triples[flip][:, [0, 2, 1]]
    return triples


def unit_mesh(shape: str, gene) -> Tuple[np.ndarray, np.ndarray]:
    """The mesh in unit-cube coordinates: ``(vertices, faces)``."""
    if shape == RADIAL_MESH:
        return radial_vertices(gene.radii), np.array(radial_faces())
    if shape == HULL_MESH:
        points = np.asarray(gene.points, dtype=float)
        return points, hull_faces(points)
    if shape == SUPERQUADRIC:
        return superquadric_vertices(gene), np.array(superquadric_faces())
    raise ValueError(f"Not a mesh shape: {shape!r}")


def body_mesh(
    shape: str,
    gene,
    size: Sequence[float],
    center: Sequence[float],
    mirrored: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """The mesh in its body's frame: scaled by ``size``, moved to ``center``.

    ``mirrored`` (a body whose symmetry reflection has determinant -1) flips
    local z, the same flip ``phenotype._reflect_rotation_matrix`` folds into
    the body frame, so the copy is the mirror image of the original shape.
    """
    vertices, faces = unit_mesh(shape, gene)
    vertices = vertices * np.asarray(size, dtype=float)
    if mirrored:
        vertices = vertices * np.array((1.0, 1.0, -1.0))
        faces = faces[:, [0, 2, 1]]
    return vertices + np.asarray(center, dtype=float), faces


def ray_surface_hit(
    vertices: np.ndarray,
    faces: np.ndarray,
    start: Sequence[float],
    end: Sequence[float],
) -> Optional[np.ndarray]:
    """First point where the segment ``start``->``end`` meets the mesh."""
    origin = np.asarray(start, dtype=float)
    direction = np.asarray(end, dtype=float) - origin
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    edge1, edge2 = b - a, c - a
    p = np.cross(direction, edge2)
    det = np.einsum("ij,ij->i", edge1, p)
    valid = np.abs(det) > 1e-12
    inv = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
    offset = origin - a
    u = np.einsum("ij,ij->i", offset, p) * inv
    q = np.cross(offset, edge1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", edge2, q) * inv
    eps = 1e-9
    hit = valid & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (t >= -eps) & (t <= 1 + eps)
    if not hit.any():
        return None
    return origin + float(t[hit].min()) * direction


def project_to_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    point: Sequence[float],
    center: Sequence[float],
) -> Tuple[float, float, float]:
    """Move a bounding-box surface point onto the mesh, toward ``center``.

    Falls back to the vertex centroid as the target, then to ``point`` itself,
    when the ray misses (a hull that does not contain the center).
    """
    for target in (center, vertices.mean(axis=0)):
        hit = ray_surface_hit(vertices, faces, point, target)
        if hit is not None:
            return tuple(float(value) for value in hit)
    return tuple(float(value) for value in point)


def mesh_xml_arrays(
    shape: str,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """What to write into the MJCF ``<mesh>``: hull meshes give vertices only,
    so MuJoCo draws and collides their exact convex hull."""
    return vertices, None if shape == HULL_MESH else faces


# Converting primitives to meshes ------------------------------------------


def primitive_inside(shape: str, size: Sequence[float]) -> Callable[[np.ndarray], bool]:
    """An inside test, in unit-cube coordinates, for primitive ``shape`` of
    half-extents ``size`` squeezed into its size box (capsule caps included)."""
    sx, sy, sz = (float(value) for value in size)
    if shape == "box":
        return lambda u: bool(np.all(np.abs(u) <= 1.0))
    if shape in ("ellipsoid", "sphere"):
        return lambda u: float(u @ u) <= 1.0
    if shape == "cylinder":
        return lambda u: abs(u[0]) <= 1.0 and u[1] ** 2 + u[2] ** 2 <= 1.0
    if shape == "capsule":
        radius = min(sy, sz)
        reach = sx + radius
        scale = np.array((reach, radius, radius))

        def inside(u: np.ndarray) -> bool:
            point = u * scale
            along = min(max(point[0], -sx), sx)
            return (point[0] - along) ** 2 + point[1] ** 2 + point[2] ** 2 <= radius ** 2

        return inside
    raise ValueError(f"Not a primitive shape: {shape!r}")


def _surface_fraction(inside: Callable[[np.ndarray], bool], cube_point: np.ndarray) -> float:
    """Fraction of the way along center->cube_point that is still inside."""
    if inside(cube_point):
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(30):
        middle = (low + high) / 2.0
        if inside(cube_point * middle):
            low = middle
        else:
            high = middle
    return low


def radial_radii_for_primitive(shape: str, size: Sequence[float]) -> Tuple[float, ...]:
    inside = primitive_inside(shape, size)
    return tuple(
        min(max(_surface_fraction(inside, point), MIN_RADIAL_RADIUS), MAX_RADIAL_RADIUS)
        for point in _radial_cube_points()
    )


@lru_cache(maxsize=None)
def _hull_sample_directions() -> np.ndarray:
    axes = np.vstack((np.eye(3), -np.eye(3)))
    corners = np.asarray(list(itertools.product((-1.0, 1.0), repeat=3)))
    icosahedron = radial_directions()[:12]
    return np.vstack((axes, corners, icosahedron))


def hull_points_for_primitive(shape: str, size: Sequence[float]) -> Tuple[Tuple[float, float, float], ...]:
    inside = primitive_inside(shape, size)
    points = []
    for direction in _hull_sample_directions():
        cube_point = direction / np.max(np.abs(direction))
        point = cube_point * _surface_fraction(inside, cube_point)
        points.append(tuple(float(value) for value in point))
    return tuple(points)


SUPERQUADRIC_EXPONENTS_FOR_PRIMITIVE = {
    "box": (0.1, 0.1),
    "ellipsoid": (1.0, 1.0),
    "sphere": (1.0, 1.0),
    "cylinder": (0.1, 1.0),
    "capsule": (0.5, 1.0),
}
