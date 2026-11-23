"""Tests for the optional neural network features (NeuralSpec) and their runtime."""

import math
import random

import mujoco
import numpy as np
import pytest

from evc3d.control import (
    NeuralRuntime,
    apply_controller,
    create_brain_runtime,
    _neural_observation,
)
from evc3d.controller_spec import (
    OUTPUT_SMOOTHING,
    NeuralSpec,
    normalized_neural_parameters,
    zero_neural_parameters,
)
from evc3d.evaluation import evaluate_task
from evc3d.evolution_tasks.walking_x import (
    TASK_DEFINITION as WALKING_X_TASK,
    WalkingEvaluationConfig,
)
from evc3d.genes import ConnectionGene, NodeGene
from evc3d.genotype_io import (
    configure_neural,
    load_genotype_from_json,
    save_genotype_to_json,
)
from evc3d.phenotype import PhenotypeBuilder
from helpers import GENOTYPE_PATH, make_definition, tree_genotype, tree_node

ALL_FEATURES = ("cos", "parent_angle", "contact", "prev_output", "recurrent", "norm", "local", "smooth")


def _chain_genotype(features=(), hidden_size=16, limb_joint="hinge"):
    genotype = tree_genotype(
        root="body",
        nodes={
            "body": tree_node(
                name="body",
                size=(0.2, 0.2, 0.2),
                joint_type="free",
                children=[ConnectionGene(child="segment", axis=(0, 1, 0))],
            ),
            "segment": tree_node(
                name="segment",
                size=(0.15, 0.1, 0.1),
                joint_type="hinge",
                children=[ConnectionGene(child="limb", axis=(0, 1, 0))],
            ),
            "limb": NodeGene(name="limb", size=(0.1, 0.1, 0.1), joint_type=limb_joint),
        },
    )
    genotype.global_control_freq = 2.0
    return configure_neural(genotype, features, hidden_size)


def _scene(genotype):
    builder = PhenotypeBuilder(genotype, make_definition(max_body_count=10))
    model = mujoco.MjModel.from_xml_string(builder.build())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return builder, model, data


def _controller_for(builder, joint_substring):
    return next(c for c in builder.actuator_controllers if joint_substring in c.joint_name)


def test_spec_dimensions_and_canonical_order():
    assert NeuralSpec().input_dim("hinge") == 13 and NeuralSpec().input_dim("ball") == 18
    spec = NeuralSpec(("recurrent", "cos", "norm", "prev_output"), hidden_size=8)
    assert spec.features == ("cos", "prev_output", "recurrent", "norm")
    assert spec.input_dim("hinge") == 13 + 1 + 1 + 8
    assert spec.input_dim("ball") == 18 + 1 + 3 + 8
    assert spec.stateful and not NeuralSpec(("cos", "norm", "local")).stateful


@pytest.mark.parametrize("bad", [("nope",), ("cos", "cos")])
def test_spec_rejects_bad_features(bad):
    with pytest.raises(ValueError):
        NeuralSpec(bad)


@pytest.mark.parametrize("hidden", [0, -3, True, 2.5])
def test_spec_rejects_bad_hidden_size(hidden):
    with pytest.raises(ValueError):
        NeuralSpec((), hidden)


def test_zero_and_normalized_parameters_follow_spec():
    spec = NeuralSpec(("cos", "recurrent"), hidden_size=4)
    w1, b1, w2, b2 = zero_neural_parameters("hinge", spec)
    assert (len(w1), len(w1[0]), len(b1), len(w2), len(w2[0])) == (4, 13 + 1 + 4, 4, 1, 4)
    assert normalized_neural_parameters("hinge", w1, b1, w2, b2, spec)[0] == w1
    with pytest.raises(ValueError):
        normalized_neural_parameters("hinge", w1, b1, w2, b2)  # wrong shape for default spec


def test_configure_neural_resizes_weights_and_keeps_bodies():
    original = load_genotype_from_json(GENOTYPE_PATH)
    configured = configure_neural(original, ("cos", "prev_output"), 6)
    assert configured is not original
    assert original.neural_features == () and original.neural_hidden_size == 16
    for connection in configured.connections.values():
        joint_type = configured.nodes[connection.child].joint_type
        if joint_type in ("hinge", "slide", "ball"):
            assert len(connection.neural_w1) == 6
            assert len(connection.neural_w1[0]) == configured.neural_spec.input_dim(joint_type)
            assert not any(v for row in connection.neural_w1 for v in row)
    assert configured.nodes.keys() == original.nodes.keys()


def test_configure_neural_requires_neural_mode():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    genotype.control_mode = "sine"
    with pytest.raises(ValueError):
        configure_neural(genotype, ("cos",))


def test_spec_round_trips_through_json(tmp_path):
    genotype = _chain_genotype(("cos", "recurrent", "norm"), hidden_size=5)
    path = tmp_path / "g.json"
    save_genotype_to_json(genotype, path)
    loaded = load_genotype_from_json(path)
    assert loaded.neural_features == ("cos", "recurrent", "norm")
    assert loaded.neural_hidden_size == 5
    limb = next(c for c in loaded.connections.values() if c.child == "limb")
    assert len(limb.neural_w1) == 5 and len(limb.neural_w1[0]) == 13 + 1 + 5


def test_genotype_without_spec_fields_loads_with_default_layout():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    assert genotype.neural_features == () and genotype.neural_hidden_size == 16


def test_observation_features():
    genotype = _chain_genotype(("cos", "parent_angle", "contact"))
    builder, model, data = _scene(genotype)
    limb = _controller_for(builder, "limb")
    segment = _controller_for(builder, "segment")
    segment_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, segment.joint_name)
    data.qpos[model.jnt_qposadr[segment_joint]] = 0.4
    data.time = 0.3
    limb_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, limb.joint_name)
    limb_body = int(model.jnt_bodyid[limb_joint])

    plain = _neural_observation(model, data, limb, set(), None)
    touching = _neural_observation(model, data, limb, {limb_body}, None)

    assert len(plain) == 13 + 3
    assert plain[12] == pytest.approx(math.sin(2.0 * 0.3))      # base oscillator
    assert plain[13] == pytest.approx(math.cos(2.0 * 0.3))      # cos
    assert plain[14] == pytest.approx(0.4)                      # parent joint angle
    assert plain[15] == 0.0 and touching[15] == 1.0             # contact
    # a joint whose parent is the free root has no articulated ancestor
    assert _neural_observation(model, data, segment, set(), None)[14] == 0.0


def test_norm_keeps_velocities_in_unit_range():
    builder, model, data = _scene(_chain_genotype(("norm",)))
    data.qvel[:6] = 500.0
    mujoco.mj_forward(model, data)
    controller = _controller_for(builder, "limb")
    observation = _neural_observation(model, data, controller, set(), None)
    assert np.all(np.abs(observation) <= 1.0 + 1e-9)
    raw = _neural_observation(
        model, data, controller.__class__(**{**controller.__dict__, "neural_spec": NeuralSpec()}), set(), None
    )
    assert np.max(np.abs(raw)) > 10


def test_local_frame_rotates_root_velocity_and_up():
    builder, model, data = _scene(_chain_genotype(("local",)))
    controller = _controller_for(builder, "limb")
    data.qpos[3:7] = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]  # 90 deg about z
    data.qvel[0:3] = [0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    data.cvel[1, 3:6] = [1.0, 0.0, 0.0]  # world-frame linear velocity along +x
    rotation = data.xmat[1].reshape(3, 3)
    observation = _neural_observation(model, data, controller, set(), None)
    # layout for hinge: bias, pos, vel, up(3), lin(3), ang(3), osc
    assert np.allclose(observation[3:6], rotation[2, :])
    assert np.allclose(observation[6:9], rotation.T @ np.array([1.0, 0.0, 0.0]))
    assert observation[6] == pytest.approx(0.0, abs=1e-9)  # world +x is local -y after the turn


def _set_output_bias(controller, value):
    controller.neural_b2 = tuple(value for _ in controller.neural_b2)


def test_prev_output_and_recurrent_state_is_carried_between_steps():
    genotype = _chain_genotype(("prev_output", "recurrent"), hidden_size=4)
    builder, model, data = _scene(genotype)
    limb = _controller_for(builder, "limb")
    limb.neural_b1 = (0.5,) * 4
    _set_output_bias(limb, 2.0)
    runtime = create_brain_runtime(
        model, builder.brain_spec, 1, builder.actuator_controllers
    )
    assert isinstance(runtime, NeuralRuntime)
    assert set(runtime.states) == {c.joint_name for c in builder.actuator_controllers}

    apply_controller(model, data, builder.actuator_controllers, runtime)
    state = runtime.states[limb.joint_name]
    assert np.allclose(state["hidden"], math.tanh(0.5))
    assert state["output"][0] == pytest.approx(math.tanh(2.0))
    observation = _neural_observation(model, data, limb, set(), state)
    assert observation[13] == pytest.approx(math.tanh(2.0))        # prev_output
    assert np.allclose(observation[14:18], math.tanh(0.5))          # recurrent


def test_smooth_output_moves_toward_target_gradually():
    builder, model, data = _scene(_chain_genotype(("smooth",)))
    limb = _controller_for(builder, "limb")
    _set_output_bias(limb, 5.0)  # raw output ~ 1
    runtime = create_brain_runtime(model, builder.brain_spec, 1, builder.actuator_controllers)
    first = runtime.states[limb.joint_name]["output"].copy()
    apply_controller(model, data, builder.actuator_controllers, runtime)
    after_one = runtime.states[limb.joint_name]["output"][0]
    apply_controller(model, data, builder.actuator_controllers, runtime)
    after_two = runtime.states[limb.joint_name]["output"][0]
    target = math.tanh(5.0)
    assert first[0] == 0.0
    assert after_one == pytest.approx(OUTPUT_SMOOTHING * target)
    assert after_two == pytest.approx(after_one + OUTPUT_SMOOTHING * (target - after_one))


def test_stateless_specs_need_no_runtime():
    builder, model, data = _scene(_chain_genotype(("cos", "norm", "local", "parent_angle", "contact")))
    assert create_brain_runtime(model, builder.brain_spec, 1, builder.actuator_controllers) is None
    apply_controller(model, data, builder.actuator_controllers, None)  # runs without error


def test_hidden_size_changes_network_width():
    builder, model, data = _scene(_chain_genotype(hidden_size=3))
    limb = _controller_for(builder, "limb")
    assert len(limb.neural_w1) == 3 and len(limb.neural_w2[0]) == 3
    apply_controller(model, data, builder.actuator_controllers, None)


def _limb_connection(genotype):
    return next(c for c in genotype.connections.values() if c.child == "limb")


def test_hinge_to_ball_carries_extra_feature_columns():
    genotype = _chain_genotype(("cos", "recurrent"), hidden_size=4)
    connection = _limb_connection(genotype)
    width = 13 + 1 + 4
    row = tuple(float(i) for i in range(width))
    connection.neural_w1 = tuple(row for _ in range(4))
    genotype.nodes["limb"].joint_type = "ball"
    genotype._reset_incoming_neural_parameters("limb", random.Random(1))
    new_row = connection.neural_w1[0]
    assert len(new_row) == 18 + 1 + 4
    assert new_row[17:] == row[12:]                      # oscillator + cos + recurrent
    # and back to a hinge keeps them too
    genotype.nodes["limb"].joint_type = "hinge"
    genotype._reset_incoming_neural_parameters("limb", random.Random(2))
    assert len(connection.neural_w1[0]) == width
    assert connection.neural_w1[0][12:] == row[12:]


def test_hinge_to_ball_with_prev_output_reinitializes_to_the_right_shape():
    genotype = _chain_genotype(("prev_output",), hidden_size=4)
    genotype.nodes["limb"].joint_type = "ball"
    genotype._reset_incoming_neural_parameters("limb", random.Random(3))
    connection = _limb_connection(genotype)
    assert len(connection.neural_w1[0]) == genotype.neural_spec.input_dim("ball")
    assert len(connection.neural_w2) == 3


def test_new_connections_use_the_spec_during_mutation():
    genotype = _chain_genotype(("cos", "recurrent", "prev_output"), hidden_size=5)
    rng = random.Random(7)
    for _ in range(40):
        genotype.mutation(num_mutations=3, rng=rng)
    spec = genotype.neural_spec
    for connection in genotype.connections.values():
        joint_type = genotype.nodes[connection.child].joint_type
        if joint_type in ("hinge", "slide", "ball") and connection.neural_w1:
            assert len(connection.neural_w1) == 5
            assert len(connection.neural_w1[0]) == spec.input_dim(joint_type)


def test_all_features_evaluate_to_finite_fitness_after_mutation():
    genotype = configure_neural(load_genotype_from_json(GENOTYPE_PATH), ALL_FEATURES, 8)
    rng = random.Random(11)
    for _ in range(10):
        genotype.mutation(num_mutations=3, rng=rng, allow_topology_mutations=False)
    result = evaluate_task(
        genotype,
        WALKING_X_TASK,
        WalkingEvaluationConfig(episode_seconds=0.3, settle_seconds=0.1),
    )
    assert math.isfinite(result.fitness)
