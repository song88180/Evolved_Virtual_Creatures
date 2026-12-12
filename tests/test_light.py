"""Light sensing: ``evc3d.light`` math and eyes sensing a light source end to end.

Covers the reading formulas, the phenotype's eyes and light-source site, the
neural eye reader and eye weights, graph light sensors, and that mirrored eyes
report mirror-image readings.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from evc3d.brain_genes import BrainEffector, BrainGene, BrainNeuron, parse_source
from evc3d.control import EyeReader, apply_controller, create_brain_runtime
from evc3d.genes import ConnectionGene, euler_degrees_to_matrix
from evc3d.light import (
    LIGHT_REFERENCE_DISTANCE,
    LIGHT_SOURCE_SITE,
    eye_reading,
)
from evc3d.phenotype import PhenotypeBuilder
from helpers import make_definition, tree_genotype, tree_node

IDENTITY = np.eye(3)


def _site_id(model):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, LIGHT_SOURCE_SITE)


def _move_light(model, data, position):
    site = _site_id(model)
    model.site_sameframe[site] = 0
    model.site_pos[site] = position
    mujoco.mj_forward(model, data)


def _target_definition(**config):
    return make_definition("swimming_target", **config)


def _eyed_genotype(
    control_mode="graph",
    symmetry=(),
    orientation=(0.0, 0.0, 0.0),
    surface_uv=(0.5, 0.3),
    **kwargs,
):
    """A box root with one eye (two with ``symmetry``) on its +x face."""
    return tree_genotype(
        "root",
        {
            "root": tree_node(
                "root",
                (0.2, 0.2, 0.2),
                joint_type="free",
                children=[
                    ConnectionGene(
                        child="eye",
                        axis=(0.0, 1.0, 0.0),
                        parent_face="+x",
                        surface_uv=surface_uv,
                        symmetry=symmetry,
                        orientation=orientation,
                    )
                ],
            ),
            "eye": tree_node(
                "eye", (0.05, 0.05, 0.05), joint_type="fixed", shape="sphere", part="eye"
            ),
        },
        control_mode=control_mode,
        **kwargs,
    )


def _build(genotype, definition=None):
    builder = PhenotypeBuilder(genotype, definition or _target_definition())
    model = mujoco.MjModel.from_xml_string(builder.build())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return builder, model, data


# --- reading math ---------------------------------------------------------


def test_intensity_falls_off_with_distance():
    assert eye_reading((0, 0, 0), IDENTITY, (0, 0, 0))[0] == 1.0
    assert eye_reading((0, 0, 0), IDENTITY, (LIGHT_REFERENCE_DISTANCE, 0, 0))[0] == 0.5
    near = eye_reading((0, 0, 0), IDENTITY, (0.5, 0, 0))[0]
    far = eye_reading((0, 0, 0), IDENTITY, (3.0, 0, 0))[0]
    assert 1.0 > near > far > 0.0


@pytest.mark.parametrize(
    "source, azimuth, elevation",
    (
        ((2.0, 0.0, 0.0), 0.0, 0.0),  # straight ahead
        ((0.0, 2.0, 0.0), 0.5, 0.0),  # to the left (+y)
        ((0.0, -2.0, 0.0), -0.5, 0.0),  # to the right
        ((0.0, 0.0, 2.0), 0.0, 1.0),  # straight up
        ((1.0, 0.0, -1.0), 0.0, -0.5),  # 45 degrees down
        ((-2.0, 0.0, 0.0), 1.0, 0.0),  # behind
    ),
)
def test_angles_are_measured_from_the_eye_forward_axis(source, azimuth, elevation):
    _, measured_azimuth, measured_elevation = eye_reading((0, 0, 0), IDENTITY, source)
    assert measured_azimuth == pytest.approx(azimuth)
    assert measured_elevation == pytest.approx(elevation)


def test_angles_are_in_the_eye_frame():
    # Eye turned 90 degrees left: a light on the world +y axis is ahead of it.
    rotation = euler_degrees_to_matrix((0.0, 0.0, 90.0))
    _, azimuth, elevation = eye_reading((1, 1, 0), rotation, (1, 3, 0))
    assert azimuth == pytest.approx(0.0, abs=1e-12)
    assert elevation == pytest.approx(0.0, abs=1e-12)


def test_direction_reads_zero_when_the_light_is_at_the_eye():
    assert eye_reading((1, 2, 3), IDENTITY, (1, 2, 3)) == (1.0, 0.0, 0.0)


def test_reflection_determinant_mirrors_the_elevation():
    _, azimuth, elevation = eye_reading((0, 0, 0), IDENTITY, (1, 1, 1))
    _, mirrored_azimuth, mirrored_elevation = eye_reading(
        (0, 0, 0), IDENTITY, (1, 1, 1), reflection_determinant=-1.0
    )
    assert mirrored_azimuth == azimuth
    assert mirrored_elevation == pytest.approx(-elevation)


# --- phenotype -------------------------------------------------------------


def test_eyes_build_as_sphere_geoms_and_are_recorded_in_build_order():
    builder, model, _ = _build(_eyed_genotype(symmetry=("xz",)))
    assert [eye.reflection_determinant for eye in builder.eyes] == [1.0, -1.0]
    for eye in builder.eyes:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, eye.body_name)
        geom = int(model.body_geomadr[body])
        assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SPHERE
        assert model.geom_size[geom, 0] == pytest.approx(0.01)  # EYE_RADIUS


def test_light_source_site_exists_only_in_light_source_environments():
    _, target_model, _ = _build(_eyed_genotype())
    _, plain_model, _ = _build(_eyed_genotype(), make_definition("swimming_away"))
    assert _site_id(target_model) >= 0
    assert _site_id(plain_model) < 0
    # The site is part of the world, not a creature body.
    assert target_model.site_bodyid[_site_id(target_model)] == 0


def test_eye_reader_reads_every_eye_and_zero_without_a_light_source():
    builder, model, data = _build(_eyed_genotype(symmetry=("xz",)))
    _move_light(model, data, (2.0, 0.0, 0.6))
    values = EyeReader(model, builder.eyes).read(model, data)
    assert values.shape == (6,)
    assert values[0] > 0.0 and values[3] > 0.0
    # The light is on the mirror plane, so the mirrored eyes read it alike.
    assert values[:3] == pytest.approx(values[3:])
    assert values[1] < 0.0  # the +y eye sees it to its right

    builder, model, data = _build(_eyed_genotype(), make_definition("swimming_away"))
    assert not EyeReader(model, builder.eyes).read(model, data).any()


@pytest.mark.parametrize("orientation", ((0.0, 0.0, 0.0), (20.0, -35.0, 50.0)))
def test_mirrored_eyes_report_mirror_image_readings(orientation):
    builder, model, data = _build(
        _eyed_genotype(symmetry=("xz",), orientation=orientation)
    )
    light = np.array((0.9, 0.7, 1.1))
    mirrored = light * (1.0, -1.0, 1.0)  # mirror across the root's xz plane
    root = model.body_pos[1]
    readings = []
    for eye, source in zip(builder.eyes, (light, mirrored)):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, eye.body_name)
        readings.append(
            eye_reading(
                data.xpos[body],
                data.xmat[body].reshape(3, 3),
                source + root * (1.0, 0.0, 1.0),
                eye.reflection_determinant,
            )
        )
    assert readings[0] == pytest.approx(readings[1])


# --- graph brains ----------------------------------------------------------


def test_light_sources_parse_and_reserve_their_names():
    parsed = parse_source("node:eye:lightaz")
    assert (parsed.kind, parsed.item) == ("light", "lightaz")
    with pytest.raises(ValueError, match="light sensor"):
        parse_source("self:lightx")
    with pytest.raises(ValueError, match="Invalid neuron name"):
        BrainNeuron(name="lighthouse")


def _steering_genotype():
    """Root with a hinged fin whose effector is the eye's azimuth."""
    genotype = _eyed_genotype(surface_uv=(0.0, 0.0))
    genotype.nodes["fin"] = tree_node(
        "fin", (0.1, 0.02, 0.05), joint_type="hinge"
    ).gene
    genotype.nodes["fin"].brain = BrainGene(
        effectors=[BrainEffector("node:eye:lightaz", 1.0)]
    )
    genotype.connections["fin_connection"] = ConnectionGene(
        name="fin_connection",
        child="fin",
        axis=(0.0, 0.0, 1.0),
        parent_face="-x",
        orientation=(0.0, 0.0, 180.0),
    )
    genotype.nodes["root"].child_connections.append("fin_connection")
    return genotype


def test_graph_brain_reads_the_eye_and_steers_by_the_light_side():
    builder, model, data = _build(_steering_genotype())
    controls = []
    for side in (1.0, -1.0):
        _move_light(model, data, (1.0, side, 0.6))
        brain = create_brain_runtime(model, builder.brain_spec)
        brain.step(model, data)
        controls.append(float(data.ctrl[0]))
    assert controls[0] > 0.1
    assert controls[1] == pytest.approx(-controls[0])


def test_light_sources_on_parts_that_are_not_eyes_read_zero():
    genotype = _steering_genotype()
    genotype.nodes["fin"].brain.effectors = [BrainEffector("self:light", 1.0)]
    builder, _, _ = _build(genotype)
    assert not builder.brain_spec.sensors
    assert builder.brain_spec.effectors[0].slot == -1
    assert builder.brain_spec.effectors[0].weight == 0.0


# --- neural networks -------------------------------------------------------


def _neural_eyed_genotype(eye_weights):
    genotype = _steering_genotype()
    genotype.control_mode = "neural"
    genotype.nodes["fin"].brain = BrainGene()
    for connection in genotype.connections.values():
        connection.neural_output_axes = (connection.axis,)
    fin = genotype.connections["fin_connection"]
    hidden = genotype.neural_hidden_size
    fin.neural_w1 = tuple((0.0,) * 13 for _ in range(hidden))
    fin.neural_b1 = (0.0,) * hidden
    fin.neural_w2 = ((1.0,) + (0.0,) * (hidden - 1),)
    fin.neural_b2 = (0.0,)
    fin.neural_eye_w1 = eye_weights
    return genotype


def test_neural_eye_weights_feed_the_light_into_the_network():
    hidden = 16
    weights = tuple((0.0, 2.0, 0.0) if row == 0 else (0.0, 0.0, 0.0) for row in range(hidden))
    builder, model, data = _build(_neural_eyed_genotype(weights))
    controls = []
    for side in (1.0, -1.0):
        _move_light(model, data, (1.0, side, 0.6))
        runtime = create_brain_runtime(
            model, None, 1, builder.actuator_controllers, builder.eyes
        )
        apply_controller(model, data, builder.actuator_controllers, runtime)
        controls.append(float(data.ctrl[0]))
    assert controls[0] > 0.1
    assert controls[1] == pytest.approx(-controls[0])


def test_neural_networks_without_eye_weights_need_no_eye_reader():
    builder, model, _ = _build(_neural_eyed_genotype(()))
    assert create_brain_runtime(
        model, None, 1, builder.actuator_controllers, builder.eyes
    ) is None


def test_eye_weights_for_missing_eyes_are_ignored():
    # Weights for three eyes on a body with one: the extra columns do nothing.
    hidden = 16
    one_eye = tuple((0.0, 2.0, 0.0) if row == 0 else (0.0,) * 3 for row in range(hidden))
    three_eyes = tuple(row + (5.0,) * 6 for row in one_eye)
    outputs = []
    for weights in (one_eye, three_eyes):
        builder, model, data = _build(_neural_eyed_genotype(weights))
        _move_light(model, data, (1.0, 1.0, 0.6))
        runtime = create_brain_runtime(
            model, None, 1, builder.actuator_controllers, builder.eyes
        )
        apply_controller(model, data, builder.actuator_controllers, runtime)
        outputs.append(float(data.ctrl[0]))
    assert outputs[0] == pytest.approx(outputs[1])


def _mirrored_fins_genotype():
    """Mirrored eyes (+x face) and mirrored fins (-x face), both off-centre in y.

    Each fin's network turns its first eye's azimuth into its command.
    """
    genotype = _eyed_genotype(symmetry=("xz",), surface_uv=(0.6, 0.0))
    genotype.control_mode = "neural"
    genotype.nodes["fin"] = tree_node("fin", (0.1, 0.02, 0.05), joint_type="hinge").gene
    genotype.connections["fin_connection"] = ConnectionGene(
        name="fin_connection",
        child="fin",
        axis=(0.0, 0.0, 1.0),
        parent_face="-x",
        surface_uv=(0.6, 0.0),
        symmetry=("xz",),
        orientation=(0.0, 0.0, 180.0),
    )
    genotype.nodes["root"].child_connections.append("fin_connection")
    hidden = genotype.neural_hidden_size
    for connection in genotype.connections.values():
        connection.neural_output_axes = (connection.axis,)
    fin = genotype.connections["fin_connection"]
    fin.neural_w1 = tuple((0.0,) * 13 for _ in range(hidden))
    fin.neural_b1 = (0.0,) * hidden
    fin.neural_w2 = ((1.0,) + (0.0,) * (hidden - 1),)
    fin.neural_b2 = (0.0,)
    fin.neural_eye_w1 = tuple(
        (0.0, 2.0, 0.0) if row == 0 else (0.0, 0.0, 0.0) for row in range(hidden)
    )
    return genotype


def test_each_joint_reads_the_nearest_eye_first_so_mirrored_fins_steer():
    builder, model, data = _build(_mirrored_fins_genotype())
    commands = {}
    for side in (1.0, -1.0):
        _move_light(model, data, (0.0, 2.0 * side, 0.6))
        runtime = create_brain_runtime(
            model, None, 1, builder.actuator_controllers, builder.eyes
        )
        apply_controller(model, data, builder.actuator_controllers, runtime)
        commands[side] = (float(data.ctrl[0]), float(data.ctrl[1]))
    # A light on one side drives the two fins differently...
    assert commands[1.0][0] != pytest.approx(commands[1.0][1])
    # ...and the mirrored light swaps them: the response is mirror-symmetric.
    assert commands[-1.0] == pytest.approx(commands[1.0][::-1])


def test_eyes_keep_the_fixed_radius_when_a_connection_scales_its_children():
    genotype = _eyed_genotype()
    genotype.nodes["root"].recursive_limit = 3
    eye_connection = genotype.connections[genotype.nodes["root"].child_connections[0]]
    eye_connection.scale = 2.0
    # A second connection to the eye from the eye itself: orders 1, 2, 3 would
    # scale an ordinary part by 1, 2 and 4.
    genotype.nodes["eye"].recursive_limit = 3
    genotype.nodes["eye"].child_connections.append(eye_connection.name)
    builder, model, _ = _build(genotype)
    assert len(builder.eyes) == 3
    for eye in builder.eyes:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, eye.body_name)
        assert model.geom_size[int(model.body_geomadr[body]), 0] == pytest.approx(0.01)
