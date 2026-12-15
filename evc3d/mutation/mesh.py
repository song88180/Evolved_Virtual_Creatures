"""Mesh body parts: mutating a mesh gene, and switching a part to or from a mesh shape.

A run reaches at most one mesh kind, ``mesh_shape`` (``mutation(mesh_shape=...)``,
``evc3d evolve --mesh-shape``): shape mutation then moves between the simple
shapes and that mesh shape, never between mesh kinds. A part that already has
a mesh of another kind (from a seed) keeps mutating its mesh gene and may
become a simple shape. Without ``mesh_shape`` no extra random draws are made
for genotypes without mesh parts, so such runs reproduce exactly.
"""

from __future__ import annotations

import math
import random
from typing import Optional, Tuple

from ..genes import (
    BODY_SHAPES,
    HULL_MESH,
    MAX_HULL_POINTS,
    MAX_RADIAL_RADIUS,
    MESH_SHAPES,
    MIN_HULL_POINTS,
    MIN_HULL_THICKNESS,
    MIN_RADIAL_RADIUS,
    RADIAL_MESH,
    SUPERQUADRIC_BEND_LIMIT,
    SUPERQUADRIC_EXPONENT_RANGE,
    SUPERQUADRIC_TAPER_LIMIT,
    SUPERQUADRIC_TWIST_LIMIT,
    HullMeshGene,
    NodeGene,
    RadialMeshGene,
    SuperquadricGene,
    mesh_gene_for_primitive,
)
from .settings import MutationSettings


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


class MeshMutationMixin(MutationSettings):
    """Mesh gene mutation part of ``GenotypeMutationMixin``."""

    def _mesh_shape_for_mutation(self) -> Optional[str]:
        return getattr(self, "_mesh_shape_for_mutation_value", None)

    def _body_shapes_for_mutation(self, current_shape: str) -> Tuple[str, ...]:
        """Shapes a body part with ``current_shape`` may change to."""
        mesh_shape = self._mesh_shape_for_mutation()
        shapes = BODY_SHAPES
        if mesh_shape is not None and current_shape not in MESH_SHAPES:
            shapes = (*BODY_SHAPES, mesh_shape)
        elif mesh_shape is not None and current_shape == mesh_shape:
            shapes = BODY_SHAPES
        return tuple(shape for shape in shapes if shape != current_shape)

    def _repair_node_mesh(self, node: NodeGene, old_shape: str) -> None:
        """Give ``node`` the mesh gene its (just changed) shape needs.

        A simple shape turned mesh gets a mesh that looks like the old shape;
        a mesh turned simple shape drops its mesh gene.
        """
        if node.shape not in MESH_SHAPES:
            node.mesh = None
            return
        if old_shape == node.shape and node.mesh is not None:
            return
        primitive = old_shape if old_shape not in MESH_SHAPES else "ellipsoid"
        node.mesh = mesh_gene_for_primitive(node.shape, primitive, node.size)

    def _random_mesh_shape_choice(
        self,
        random_source: random.Random,
    ) -> str:
        """A fresh body part's shape: a simple shape or the run's mesh shape."""
        mesh_shape = self._mesh_shape_for_mutation()
        if mesh_shape is None:
            return random_source.choice(BODY_SHAPES)
        return random_source.choice((*BODY_SHAPES, mesh_shape))

    def _mutate_node_mesh(self, node: NodeGene, random_source: random.Random) -> str:
        """Apply one random operator to ``node``'s mesh gene; describe it."""
        if node.shape not in MESH_SHAPES or node.mesh is None:
            return "unchanged; the part is no longer a mesh"
        if node.shape == RADIAL_MESH:
            return self._mutate_radial_mesh(node.mesh, random_source)
        if node.shape == HULL_MESH:
            return self._mutate_hull_mesh(node.mesh, random_source)
        return self._mutate_superquadric(node.mesh, random_source)

    # Radial meshes ---------------------------------------------------------

    def _mutate_radial_mesh(self, gene: RadialMeshGene, random_source: random.Random) -> str:
        radii = list(gene.radii)
        operator = random_source.choices(
            ("nudge", "bulge", "smooth", "jitter"),
            weights=self.RADIAL_MESH_OPERATOR_WEIGHTS,
        )[0]
        if operator == "nudge":
            index = random_source.randrange(len(radii))
            radii[index] += random_source.gauss(0.0, self.RADIAL_NUDGE_STD)
            description = f"nudge vertex {index}"
        elif operator == "bulge":
            index = random_source.randrange(len(radii))
            amount = random_source.gauss(0.0, self.RADIAL_BULGE_STD)
            width = random_source.uniform(*self.RADIAL_BULGE_WIDTH_RANGE)
            import numpy as np  # only mesh parts need numpy

            from ..mesh import radial_directions

            directions = radial_directions()
            angles = np.arccos(np.clip(directions @ directions[index], -1.0, 1.0))
            weights = np.exp(-((angles / width) ** 2))
            radii = [radius + amount * float(weight) for radius, weight in zip(radii, weights)]
            description = f"{'bulge' if amount >= 0 else 'dent'} {amount:+.3f} at vertex {index}"
        elif operator == "smooth":
            from ..mesh import radial_neighbors

            neighbors = radial_neighbors()
            blend = self.RADIAL_SMOOTH_BLEND
            radii = [
                (1.0 - blend) * radius
                + blend * sum(radii[j] for j in neighbors[i]) / len(neighbors[i])
                for i, radius in enumerate(radii)
            ]
            description = "smooth"
        else:
            radii = [radius + random_source.gauss(0.0, self.RADIAL_JITTER_STD) for radius in radii]
            description = "jitter all vertices"
        gene.radii = tuple(
            _clamp(radius, MIN_RADIAL_RADIUS, MAX_RADIAL_RADIUS) for radius in radii
        )
        return description

    # Hull meshes -----------------------------------------------------------

    def _mutate_hull_mesh(self, gene: HullMeshGene, random_source: random.Random) -> str:
        operator = random_source.choices(
            ("move", "add", "remove"),
            weights=self.HULL_MESH_OPERATOR_WEIGHTS,
        )[0]
        if operator == "add" and len(gene.points) >= MAX_HULL_POINTS:
            operator = "move"
        if operator == "remove" and len(gene.points) <= MIN_HULL_POINTS:
            operator = "move"
        for _ in range(self.HULL_MESH_ATTEMPTS):
            points = list(gene.points)
            if operator == "move":
                index = random_source.randrange(len(points))
                points[index] = self._clamped_point(
                    points[index], self.HULL_MOVE_STD, random_source
                )
                description = f"move point {index}"
            elif operator == "add":
                if random_source.random() < 0.5:
                    anchor = random_source.choice(points)
                    point = self._clamped_point(anchor, self.HULL_ADD_STD, random_source)
                else:
                    point = tuple(random_source.uniform(-1.0, 1.0) for _ in range(3))
                points.append(point)
                description = f"add point ({len(points)} points)"
            else:
                index = random_source.randrange(len(points))
                points.pop(index)
                description = f"remove point {index} ({len(points)} points)"
            from ..mesh import hull_thickness

            if hull_thickness(points) >= MIN_HULL_THICKNESS:
                gene.points = tuple(points)
                return description
        return f"{operator}: unchanged; every attempt flattened the hull"

    @staticmethod
    def _clamped_point(point, std: float, random_source: random.Random):
        return tuple(
            _clamp(coordinate + random_source.gauss(0.0, std), -1.0, 1.0)
            for coordinate in point
        )

    # Superquadrics ---------------------------------------------------------

    def _mutate_superquadric(self, gene: SuperquadricGene, random_source: random.Random) -> str:
        parameter = random_source.choice(
            ("exponents", "exponents", "taper", "taper", "bend", "twist")
        )
        if parameter == "exponents":
            index = random_source.randrange(2)
            values = list(gene.exponents)
            old = values[index]
            values[index] = _clamp(
                old * math.exp(random_source.gauss(0.0, self.SUPERQUADRIC_EXPONENT_LOG_STD)),
                *SUPERQUADRIC_EXPONENT_RANGE,
            )
            gene.exponents = tuple(values)
            return f"exponents[{index}]: {old:.3f} -> {values[index]:.3f}"
        if parameter == "taper":
            index = random_source.randrange(2)
            values = list(gene.taper)
            old = values[index]
            values[index] = _clamp(
                old + random_source.gauss(0.0, self.SUPERQUADRIC_TAPER_STD),
                -SUPERQUADRIC_TAPER_LIMIT,
                SUPERQUADRIC_TAPER_LIMIT,
            )
            gene.taper = tuple(values)
            return f"taper[{index}]: {old:.3f} -> {values[index]:.3f}"
        if parameter == "bend":
            old = gene.bend
            gene.bend = _clamp(
                old + random_source.gauss(0.0, self.SUPERQUADRIC_BEND_STD),
                -SUPERQUADRIC_BEND_LIMIT,
                SUPERQUADRIC_BEND_LIMIT,
            )
            return f"bend: {old:.3f} -> {gene.bend:.3f}"
        old = gene.twist
        gene.twist = _clamp(
            old + random_source.gauss(0.0, self.SUPERQUADRIC_TWIST_STD),
            -SUPERQUADRIC_TWIST_LIMIT,
            SUPERQUADRIC_TWIST_LIMIT,
        )
        return f"twist: {old:.1f} -> {gene.twist:.1f}"

