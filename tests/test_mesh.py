"""Mesh body parts end to end: evc3d.mesh geometry, mesh genes and their JSON,
phenotype meshes (surface attachment, mirrored copies), mesh volume and
extents, and mesh mutation (evc3d.mutation.mesh)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from evc3d import mesh
from evc3d.evaluation import _creature_body_volumes
from evc3d.genes import (
    BODY_SHAPES,
    MAX_HULL_POINTS,
    MESH_SHAPES,
    MIN_HULL_POINTS,
    MIN_RADIAL_RADIUS,
    RADIAL_VERTEX_COUNT,
    ConnectionGene,
    HullMeshGene,
    NodeGene,
    RadialMeshGene,
    SuperquadricGene,
    mesh_gene_for_primitive,
)
from evc3d.genotype_io import genotype_to_dict, load_genotype_from_json
from evc3d.phenotype import PhenotypeBuilder
from evc3d.simulation import _geom_highest_world_z, _geom_lowest_world_z
from helpers import make_definition, tree_genotype, tree_node


def genotype_from_dict(data):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "genotype.json"
        path.write_text(json.dumps(data))
        return load_genotype_from_json(path)


def _signed_volume(vertices, faces):
    return float(np.linalg.det(vertices[faces]).sum()) / 6.0


def _quiet_mutation(genotype, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        genotype.mutation(**kwargs)


SHAPE_GENES = {
    "radial_mesh": RadialMeshGene(mesh.radial_radii_for_primitive("ellipsoid", (1, 1, 1))),
    "hull_mesh": HullMeshGene(),
    "superquadric": SuperquadricGene(exponents=(0.5, 2.0), taper=(0.4, -0.3), bend=0.4, twist=60),
}


# --- geometry -----------------------------------------------------------------


def test_radial_icosphere_has_42_vertices_and_closed_outward_faces():
    directions, faces = mesh.radial_directions(), mesh.radial_faces()
    assert directions.shape == (RADIAL_VERTEX_COUNT, 3)
    assert faces.shape == (80, 3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0)
    # Every edge is shared by exactly two faces (a closed surface).
    edges = {}
    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edges[(min(a, b), max(a, b))] = edges.get((min(a, b), max(a, b)), 0) + 1
    assert set(edges.values()) == {2}
    assert all(len(group) in (5, 6) for group in mesh.radial_neighbors())


@pytest.mark.parametrize("shape", MESH_SHAPES)
def test_unit_meshes_stay_in_the_unit_cube_with_outward_winding(shape):
    vertices, faces = mesh.unit_mesh(shape, SHAPE_GENES[shape])
    assert np.all(np.abs(vertices) <= 1.0 + 1e-9)
    assert _signed_volume(vertices, faces) > 0.0


def test_radial_radii_of_one_touch_the_cube():
    vertices = mesh.radial_vertices([1.0] * RADIAL_VERTEX_COUNT)
    np.testing.assert_allclose(np.max(np.abs(vertices), axis=1), 1.0)


def test_superquadric_fills_the_cube_exactly():
    vertices = mesh.superquadric_vertices(SHAPE_GENES["superquadric"])
    np.testing.assert_allclose(vertices.min(axis=0), -1.0)
    np.testing.assert_allclose(vertices.max(axis=0), 1.0)


def test_ellipsoid_like_meshes_approach_the_ellipsoid_volume():
    sphere = 4.0 / 3.0 * math.pi
    radial = mesh.unit_mesh("radial_mesh", SHAPE_GENES["radial_mesh"])
    superquadric = mesh.unit_mesh("superquadric", SuperquadricGene())
    assert _signed_volume(*radial) == pytest.approx(sphere, rel=0.15)
    assert _signed_volume(*superquadric) == pytest.approx(sphere, rel=0.06)


def test_primitive_conversions_match_their_primitives():
    assert mesh.radial_radii_for_primitive("box", (0.2, 0.1, 0.1)) == (1.0,) * RADIAL_VERTEX_COUNT
    corners = set(mesh.hull_points_for_primitive("box", (1, 1, 1)))
    assert {(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)} <= corners
    for point in mesh.hull_points_for_primitive("ellipsoid", (1, 2, 3)):
        assert np.dot(point, point) == pytest.approx(1.0, abs=1e-6)
    capsule_radii = mesh.radial_radii_for_primitive("capsule", (0.3, 0.1, 0.1))
    assert min(capsule_radii) >= MIN_RADIAL_RADIUS


def test_ray_hits_the_first_surface_and_misses_off_the_mesh():
    vertices, faces = mesh.unit_mesh("hull_mesh", HullMeshGene())
    hit = mesh.ray_surface_hit(vertices, faces, (3.0, 0.2, 0.1), (0.0, 0.2, 0.1))
    np.testing.assert_allclose(hit, (1.0, 0.2, 0.1), atol=1e-9)
    assert mesh.ray_surface_hit(vertices, faces, (3.0, 3.0, 0.0), (2.0, 3.0, 0.0)) is None


def test_projection_aims_at_the_centroid_when_the_hull_misses_the_center():
    gene = HullMeshGene(points=((0.5, 0.5, 0.5), (1, 0.5, 0.5), (0.5, 1, 0.5), (0.5, 0.5, 1)))
    vertices, faces = mesh.unit_mesh("hull_mesh", gene)
    assert mesh.ray_surface_hit(vertices, faces, (-1.0, -1.0, 0.0), (0.0, 0.0, 0.0)) is None
    point = np.array(mesh.project_to_surface(vertices, faces, (-1.0, -1.0, 0.0), (0.0, 0.0, 0.0)))
    # On the hull's slanted face x + y + z = 1.5 (or one of the x/y/z = 0.5 faces).
    assert min(abs(point.sum() - 1.5), *np.abs(point - 0.5)) < 1e-9
    empty = np.zeros((0, 3), dtype=int)
    assert mesh.project_to_surface(vertices, empty, (-1.0, -1.0, 0.0), (0, 0, 0)) == (-1.0, -1.0, 0.0)


def test_mirrored_body_mesh_is_the_z_mirror_with_outward_winding():
    gene = SHAPE_GENES["superquadric"]
    vertices, faces = mesh.body_mesh("superquadric", gene, (0.2, 0.1, 0.05), (0.2, 0, 0))
    mirrored, mirrored_faces = mesh.body_mesh(
        "superquadric", gene, (0.2, 0.1, 0.05), (0.2, 0, 0), mirrored=True
    )
    np.testing.assert_allclose(mirrored, vertices * (1, 1, -1))
    assert _signed_volume(mirrored, mirrored_faces) > 0.0


def test_hull_xml_omits_faces_so_mujoco_uses_the_exact_hull():
    vertices, faces = mesh.unit_mesh("hull_mesh", HullMeshGene())
    assert mesh.mesh_xml_arrays("hull_mesh", vertices, faces)[1] is None
    vertices, faces = mesh.unit_mesh("radial_mesh", RadialMeshGene())
    assert mesh.mesh_xml_arrays("radial_mesh", vertices, faces)[1] is faces


# --- genes and JSON -------------------------------------------------------------


def test_mesh_shapes_get_a_default_mesh_gene_and_primitives_none():
    assert isinstance(NodeGene("a", (0.1, 0.1, 0.1), shape="radial_mesh").mesh, RadialMeshGene)
    assert isinstance(NodeGene("a", (0.1, 0.1, 0.1), shape="hull_mesh").mesh, HullMeshGene)
    assert isinstance(NodeGene("a", (0.1, 0.1, 0.1), shape="superquadric").mesh, SuperquadricGene)
    assert NodeGene("a", (0.1, 0.1, 0.1)).mesh is None


def test_mesh_shapes_keep_per_axis_sizes():
    assert NodeGene("a", (0.3, 0.2, 0.1), shape="superquadric").size == (0.3, 0.2, 0.1)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(shape="box", mesh=RadialMeshGene()), "Only mesh shapes"),
        (dict(shape="radial_mesh", mesh=HullMeshGene()), "needs a RadialMeshGene"),
        (dict(shape="radial_mesh", mesh={"radii": [1.0] * 5}), "exactly 42"),
        (dict(shape="radial_mesh", mesh={"radii": [0.1] * 42}), "between"),
        (dict(shape="hull_mesh", mesh={"points": [[0, 0, 0]] * 3}), "4 to 32"),
        (dict(shape="hull_mesh", mesh={"points": [[2, 0, 0]] * 4}), "between"),
        (
            dict(shape="hull_mesh", mesh={"points": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]}),
            "flat",
        ),
        (dict(shape="superquadric", mesh={"exponents": [0.01, 1]}), "exponents"),
        (dict(shape="superquadric", mesh={"taper": [1.5, 0]}), "taper"),
        (dict(shape="superquadric", mesh={"twist": 400}), "twist"),
    ],
)
def test_invalid_mesh_genes_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        NodeGene("a", (0.1, 0.1, 0.1), **kwargs)


def _mesh_genotype(
    shape="radial_mesh", child_shape=None, symmetry=("xz",), root_mesh=None, **child
):
    child_shape = child_shape or shape
    return tree_genotype(
        "root",
        {
            "root": tree_node(
                "root",
                (0.2, 0.15, 0.1),
                joint_type="free",
                shape=shape,
                mesh=root_mesh if root_mesh is not None else copy.deepcopy(SHAPE_GENES[shape]),
                children=[
                    ConnectionGene(
                        child="leg",
                        axis=(0, 0, 1),
                        parent_face="+y",
                        surface_uv=(0.4, 0.0),
                        symmetry=symmetry,
                        orientation=(0, 0, 90),
                        **child,
                    )
                ],
            ),
            "leg": tree_node(
                "leg",
                (0.12, 0.05, 0.03),
                shape=child_shape,
                mesh=copy.deepcopy(SHAPE_GENES[child_shape]),
            ),
        },
        control_mode="sine",
    )


@pytest.mark.parametrize("shape", MESH_SHAPES)
def test_mesh_genes_round_trip_through_json(shape):
    genotype = _mesh_genotype(shape)
    data = genotype_to_dict(genotype)
    assert "mesh" in data["nodes"]["root"]
    loaded = genotype_from_dict(data)
    assert loaded.nodes["root"].mesh == genotype.nodes["root"].mesh
    assert json.dumps(genotype_to_dict(loaded)) == json.dumps(data)


def test_primitive_nodes_write_no_mesh_field():
    data = genotype_to_dict(_mesh_genotype("radial_mesh", child_shape="radial_mesh"))
    data["nodes"]["leg"].pop("mesh")
    data["nodes"]["leg"]["shape"] = "box"
    assert "mesh" not in genotype_to_dict(genotype_from_dict(data))["nodes"]["leg"]


def test_mesh_gene_for_primitive_builds_each_kind():
    for shape in MESH_SHAPES:
        for primitive in BODY_SHAPES:
            gene = mesh_gene_for_primitive(shape, primitive, (0.2, 0.1, 0.05))
            NodeGene("a", (0.2, 0.1, 0.05), shape=shape, mesh=gene)


# --- phenotype, volume and extents ----------------------------------------------


def _build(genotype, task="walking_x"):
    builder = PhenotypeBuilder(genotype, make_definition(task, max_body_count=40))
    model = mujoco.MjModel.from_xml_string(builder.build())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _mesh_world_vertices(model, data, body_name):
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{body_name}_geom")
    mesh_id = model.geom_dataid[geom_id]
    start = model.mesh_vertadr[mesh_id]
    local = model.mesh_vert[start:start + model.mesh_vertnum[mesh_id]]
    return data.geom_xpos[geom_id] + local @ data.geom_xmat[geom_id].reshape(3, 3).T


@pytest.mark.parametrize("shape", MESH_SHAPES)
def test_mesh_parts_build_as_mesh_geoms(shape):
    model, _ = _build(_mesh_genotype(shape))
    creature_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g]]
    assert model.nmesh == 3
    assert all(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in creature_geoms)


@pytest.mark.parametrize("shape", MESH_SHAPES)
def test_children_attach_on_the_mesh_surfaces(shape):
    genotype = _mesh_genotype(shape, symmetry=())
    model, data = _build(genotype)
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "root_1")
    leg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leg_2")
    joint_point = data.xpos[leg]
    # The joint point lies on the parent's surface: on its mesh, not floating
    # at the size box face (+y face at 0.15).
    root_mesh = mesh.body_mesh(
        shape, genotype.nodes["root"].mesh, genotype.nodes["root"].size, (0, 0, 0)
    )
    local = (joint_point - data.xpos[root]) @ data.xmat[root].reshape(3, 3)
    distances = []
    for face in root_mesh[1]:
        a, b, c = root_mesh[0][face]
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        distances.append(abs(np.dot(local - a, normal)))
    assert min(distances) < 1e-6
    # ...and on the child's mesh surface too: some child vertex is close and
    # the joint is on the child's hull boundary.
    leg_vertices = _mesh_world_vertices(model, data, "leg_2")
    leg_local = (leg_vertices - joint_point) @ data.xmat[leg].reshape(3, 3)
    assert leg_local[:, 0].min() == pytest.approx(0.0, abs=0.03)


@pytest.mark.parametrize("shape", MESH_SHAPES)
def test_mirrored_mesh_parts_are_mirror_images(shape):
    # The root must itself be xz-symmetric: children attach on its real
    # surface, so a lopsided root would (rightly) shift the mirrored copy.
    symmetric_root = type(SHAPE_GENES[shape])()
    model, data = _build(_mesh_genotype(shape, symmetry=("xz",), root_mesh=symmetric_root))
    original = _mesh_world_vertices(model, data, "leg_2")
    mirrored = _mesh_world_vertices(model, data, "leg_3")
    root = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "root_1")]
    reflected = (original - root) * (1, -1, 1) + root
    # Same point sets (MuJoCo may reorder vertices).
    distances = np.linalg.norm(reflected[:, None, :] - mirrored[None, :, :], axis=2)
    assert distances.min(axis=1).max() < 1e-5


@pytest.mark.parametrize("shape", MESH_SHAPES)
def test_mesh_volume_is_the_hull_volume_and_matches_mass(shape):
    definition = make_definition("walking_x", max_body_count=20)
    model, _ = _build(_mesh_genotype(shape))
    volumes = _creature_body_volumes(model)
    for body_id, volume in volumes.items():
        assert volume > 0.0
        assert model.body_mass[body_id] == pytest.approx(
            volume * definition.environment.body_density, rel=1e-6
        )


def test_box_like_hull_has_the_box_volume():
    genotype = tree_genotype(
        "root",
        {"root": tree_node("root", (0.2, 0.1, 0.05), joint_type="free", shape="hull_mesh")},
        control_mode="sine",
    )
    model, _ = _build(genotype)
    assert sum(_creature_body_volumes(model).values()) == pytest.approx(8 * 0.2 * 0.1 * 0.05)


def test_mesh_vertical_extent_uses_the_vertices():
    genotype = tree_genotype(
        "root",
        {
            "root": tree_node(
                "root",
                (0.2, 0.1, 0.05),
                joint_type="free",
                shape="hull_mesh",
                mesh=HullMeshGene(points=((-1, -1, -1), (1, -1, -1), (0, 1, -1), (0, 0, 0.5))),
            )
        },
        control_mode="sine",
    )
    model, data = _build(genotype)
    geom_id = next(g for g in range(model.ngeom) if model.geom_bodyid[g])
    root_z = data.xpos[1, 2]
    assert _geom_lowest_world_z(model, data, geom_id) == pytest.approx(root_z - 0.05)
    assert _geom_highest_world_z(model, data, geom_id) == pytest.approx(root_z + 0.025)


@pytest.mark.parametrize("task", ["walking_x", "swimming_x"])
def test_mesh_creatures_evaluate(task):
    from evc3d.evaluation import evaluate_task

    result = evaluate_task(_mesh_genotype("radial_mesh"), make_definition(task, max_body_count=20))
    assert not result.build_failed, result.failure_reason


# --- mutation -------------------------------------------------------------------


def _primitive_genotype():
    return tree_genotype(
        "root",
        {
            "root": tree_node(
                "root",
                (0.2, 0.15, 0.1),
                joint_type="free",
                children=[ConnectionGene(child="leg", axis=(0, 0, 1), parent_face="+y",
                                         orientation=(0, 0, 90))],
            ),
            "leg": tree_node("leg", (0.12, 0.05, 0.03), shape="capsule"),
        },
        control_mode="sine",
    )


def test_without_mesh_shape_primitive_genotypes_never_become_meshes():
    genotype = _primitive_genotype()
    rng = random.Random(0)
    for _ in range(200):
        _quiet_mutation(genotype, num_mutations=3, rng=rng)
        assert all(node.shape not in MESH_SHAPES for node in genotype.nodes.values())


@pytest.mark.parametrize("mesh_shape", MESH_SHAPES)
def test_mesh_shape_lets_parts_become_that_mesh_and_back(mesh_shape):
    genotype = _primitive_genotype()
    rng = random.Random(1)
    seen = set()
    for _ in range(300):
        _quiet_mutation(genotype, num_mutations=3, rng=rng, mesh_shape=mesh_shape)
        for node in genotype.nodes.values():
            seen.add(node.shape)
            assert node.shape not in set(MESH_SHAPES) - {mesh_shape}
            # Every node is still a valid gene (validation reruns on copy).
            NodeGene(**{**node.__dict__})
        genotype_from_dict(genotype_to_dict(genotype))
    assert mesh_shape in seen
    assert seen & set(BODY_SHAPES)


def test_shape_change_to_a_mesh_keeps_the_look_of_the_primitive():
    genotype = _primitive_genotype()
    genotype._mesh_shape_for_mutation_value = "radial_mesh"
    leg = genotype.nodes["leg"]
    leg.shape = "radial_mesh"
    genotype._repair_node_mesh(leg, "capsule")
    assert leg.mesh.radii == mesh.radial_radii_for_primitive("capsule", leg.size)
    leg.shape = "box"
    genotype._repair_node_mesh(leg, "radial_mesh")
    assert leg.mesh is None


def test_a_mesh_of_another_kind_can_only_become_a_simple_shape():
    genotype = _primitive_genotype()
    genotype._mesh_shape_for_mutation_value = "radial_mesh"
    assert set(genotype._body_shapes_for_mutation("superquadric")) == set(BODY_SHAPES)
    assert set(genotype._body_shapes_for_mutation("radial_mesh")) == set(BODY_SHAPES)
    assert set(genotype._body_shapes_for_mutation("box")) == {
        "ellipsoid", "capsule", "cylinder", "radial_mesh",
    }


@pytest.mark.parametrize("shape", MESH_SHAPES)
def test_mesh_operators_keep_genes_valid_and_change_them(shape):
    genotype = _mesh_genotype(shape)
    node = genotype.nodes["root"]
    rng = random.Random(3)
    changed = 0
    for _ in range(300):
        before = copy.deepcopy(node.mesh)
        genotype._mutate_node_mesh(node, rng)
        changed += node.mesh != before
        rebuilt = type(node.mesh)(**node.mesh.__dict__)
        assert rebuilt == node.mesh
    assert changed > 250
    if shape == "hull_mesh":
        assert MIN_HULL_POINTS <= len(node.mesh.points) <= MAX_HULL_POINTS


def test_mesh_parts_get_mesh_mutation_entries_in_the_pool():
    genotype = _mesh_genotype("superquadric", child_shape="superquadric")
    paths = genotype._collect_mutable_parameters(
        allow_topology_mutations=True, allow_root_mutation=True
    )
    mesh_paths = [path for path in paths if path[0] == "node" and path[2] == "mesh"]
    assert len(mesh_paths) == 2 * genotype.MESH_MUTATION_PATHS


def test_mesh_genotypes_evolve_their_meshes_without_the_mesh_shape_option():
    genotype = _mesh_genotype("radial_mesh")
    before = copy.deepcopy(genotype.nodes["root"].mesh)
    rng = random.Random(5)
    for _ in range(50):
        _quiet_mutation(genotype, num_mutations=3, rng=rng, allow_topology_mutations=False)
    root = genotype.nodes["root"]
    assert root.shape != "radial_mesh" or root.mesh != before


def test_fresh_nodes_may_be_meshes_with_a_mesh_shape():
    genotype = _primitive_genotype()
    genotype._mesh_shape_for_mutation_value = "hull_mesh"
    rng = random.Random(2)
    shapes = {genotype._random_fresh_node(genotype.nodes["root"], rng).shape for _ in range(60)}
    assert "hull_mesh" in shapes


def test_unknown_mesh_shape_is_rejected():
    with pytest.raises(ValueError, match="Unknown mesh shape"):
        _primitive_genotype().mutation(mesh_shape="blob")


def test_eyes_drop_their_mesh_gene():
    genotype = _mesh_genotype("radial_mesh", symmetry=())
    leg = genotype.nodes["leg"]
    leg.part = "eye"
    genotype._apply_part_type(leg, random.Random(0))
    assert leg.shape == "sphere" and leg.mesh is None


def test_duck_typed_genes_work_in_geometry():
    gene = SimpleNamespace(exponents=(1.0, 1.0), taper=(0.0, 0.0), bend=0.0, twist=0.0)
    assert mesh.unit_mesh("superquadric", gene)[0].shape[1] == 3


@pytest.mark.parametrize("path", sorted(Path("examples").glob("mesh_*.json")))
def test_mesh_example_seeds_load_and_build(path):
    genotype = load_genotype_from_json(path)
    assert any(node.shape in MESH_SHAPES for node in genotype.nodes.values())
    model, _ = _build(genotype)
    assert model.nmesh > 0


def test_contest_scenes_hold_both_creatures_meshes():
    from evc3d.match import build_match

    match = build_match(
        (_mesh_genotype("hull_mesh"), _mesh_genotype("superquadric")),
        make_definition("walking_cube", max_body_count=20),
    )
    names = [match.model.mesh(i).name for i in range(match.model.nmesh)]
    assert any(name.startswith("a_") for name in names)
    assert any(name.startswith("b_") for name in names)
