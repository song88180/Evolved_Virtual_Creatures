"""Tests for evc3d.simulation: episode start (placement and settling) and shared mechanics."""

from dataclasses import replace
from functools import partial

import mujoco
import numpy as np
import pytest

from evc3d.evaluation import start_rule_failure
from evc3d.evolution_tasks.flying_x import (
    FlyingEvaluationConfig,
    TASK_ENVIRONMENT as FLYING_X_ENVIRONMENT,
)
from evc3d.evolution_tasks.walking_x import (
    WalkingEvaluationConfig,
    TASK_ENVIRONMENT as WALKING_X_ENVIRONMENT,
)
from evc3d.genotype_io import build_genotype
from evc3d.phenotype import PhenotypeBuilder
from evc3d.simulation import start_episode
import evc3d.simulation as simulation
from helpers import make_definition, creature_geom_ids, placed_walker


def test_flying_initialization_raises_low_creature_above_floor():
    genotype = build_genotype(
        root="body",
        spec={
            "body": {
                "size": (0.2, 0.2, 0.8),
                "joint_type": "free",
            }
        },
    )
    model = mujoco.MjModel.from_xml_string(
        PhenotypeBuilder(
            genotype,
            make_definition(
                max_body_count=500, environment=FLYING_X_ENVIRONMENT,
            ),
        ).build()
    )
    data = mujoco.MjData(model)

    assert start_episode(
        model, data, FlyingEvaluationConfig(), FLYING_X_ENVIRONMENT,
        start_check=start_rule_failure,
    ) is None

    floor_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
    )
    body_geom_id = creature_geom_ids(model)[0]
    lowest_z = data.geom_xpos[body_geom_id, 2] - model.geom_size[body_geom_id, 2]
    assert lowest_z == pytest.approx(data.geom_xpos[floor_id, 2] + 5.0)


def test_walking_initialization_raises_low_creature_above_floor():
    genotype = build_genotype(
        root="body",
        spec={
            "body": {
                "size": (0.2, 0.2, 0.8),
                "joint_type": "free",
            }
        },
    )
    model = mujoco.MjModel.from_xml_string(
        PhenotypeBuilder(
            genotype,
            make_definition(
                max_body_count=500, environment=WALKING_X_ENVIRONMENT,
            ),
        ).build()
    )
    data = mujoco.MjData(model)

    assert start_episode(
        model, data, WalkingEvaluationConfig(), WALKING_X_ENVIRONMENT,
        start_check=start_rule_failure,
    ) is None

    floor_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
    )
    body_geom_id = creature_geom_ids(model)[0]
    lowest_z = data.geom_xpos[body_geom_id, 2] - model.geom_size[body_geom_id, 2]
    # Generic initialization applies clearance and then the configured settling pass.
    assert lowest_z == pytest.approx(data.geom_xpos[floor_id, 2], abs=2e-4)
    assert all(float(contact.dist) >= -2e-4 for contact in data.contact)


def test_skipping_start_rules_does_not_change_the_start_state():
    definition = make_definition("walking_x")
    states = []
    scored_start = partial(start_episode, start_check=start_rule_failure)
    for start in (scored_start, start_episode):  # scored start vs viewing start
        model, data = placed_walker(definition)
        assert start(model, data, definition.config, definition.environment) is None
        states.append((data.time, data.qpos.copy(), data.qvel.copy()))

    assert states[0][0] == states[1][0]
    np.testing.assert_array_equal(states[0][1], states[1][1])
    np.testing.assert_array_equal(states[0][2], states[1][2])


def test_jumper_finishes_tipping_before_scoring_or_viewing():
    # This tall box is still balanced on an edge and tipping slowly at 1 s.
    genotype = build_genotype(
        root="body",
        spec={"body": dict(size=(0.1, 0.1, 0.9), joint_type="free", orientation=(6.4, 0, 0))},
    )
    definition = make_definition("walking_jump")
    model = mujoco.MjModel.from_xml_string(PhenotypeBuilder(genotype, definition).build())
    states = []
    for check in (start_rule_failure, None):
        data = mujoco.MjData(model)
        assert start_episode(
            model, data, definition.config, definition.environment, start_check=check
        ) is None
        assert data.time == 0.0
        assert not data.qvel.any()
        floor = model.geom("floor").id
        assert simulation.has_floor_contact(model, data, floor)
        assert data.qpos[2] - data.geom_xpos[floor, 2] == pytest.approx(0.1, abs=0.001)
        states.append(data.qpos.copy())
    np.testing.assert_array_equal(*states)


def test_jump_rest_window_restarts_on_joint_motion_or_lost_contact(monkeypatch):
    definition = make_definition(
        "walking_jump", settle_seconds=0.0, rest_seconds=0.01, max_settle_seconds=0.05
    )
    model, data = placed_walker(definition)
    dt = model.opt.timestep
    assert definition.config.rest_seconds == 4 * dt

    def step(model, data):
        data.time += dt
        data.qvel[6] = 0.2 if round(data.time / dt) == 3 else 0.001

    monkeypatch.setattr(mujoco, "mj_step", step)
    monkeypatch.setattr(
        simulation, "has_floor_contact", lambda *_: round(data.time / dt) != 6
    )
    assert simulation.settle_model(model, data, definition.config) is None
    assert data.time == pytest.approx(10 * dt)
    assert not data.qvel.any()


def test_floor_clearance_without_free_root_joint_reports_reason():
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <geom name="floor" type="plane" size="1 1 0.1"/>
            <body name="body_1" pos="0 0 0.5"><geom type="box" size="0.1 0.1 0.1"/></body>
          </worldbody>
        </mujoco>
        """
    )
    environment = replace(WALKING_X_ENVIRONMENT, initial_floor_clearance=0.05)

    failure = simulation.place_creature(
        model, mujoco.MjData(model), WalkingEvaluationConfig(), environment
    )

    assert failure == "walking_x creature has no free root joint."



def test_settled_callback_runs_after_settling_and_before_the_episode_starts():
    from dataclasses import replace as replace_dataclass

    from evc3d.simulation import start_episode
    from helpers import make_definition, placed_walker

    definition = make_definition("walking_away", settle_seconds=0.2)
    seen = []

    def settled(model, data, config):
        seen.append(float(data.time))
        return None

    environment = replace_dataclass(definition.environment, settled_callback=settled)
    model, data = placed_walker(definition)
    assert start_episode(model, data, definition.config, environment) is None
    assert seen and seen[0] >= 0.2 - 1e-9  # called once settling is done
    assert data.time == 0.0  # and the episode then starts from zero

    environment = replace_dataclass(environment, settled_callback=lambda *_: "no target")
    model, data = placed_walker(definition)
    assert start_episode(model, data, definition.config, environment) == "no target"


@pytest.mark.parametrize("task", ["walking_x", "walking_away"])
def test_walkers_that_never_rest_start_from_a_standstill(monkeypatch, task):
    # A creature still rocking at max_settle_seconds is not failed: it settles
    # on with damping for at most DAMPED_RELAX_SECONDS, then starts at rest.
    definition = make_definition(
        task, settle_seconds=0.0, rest_seconds=0.01, max_settle_seconds=0.05
    )
    assert definition.config.require_rest is False
    model, data = placed_walker(definition)
    dt = model.opt.timestep
    monkeypatch.setattr(simulation, "has_floor_contact", lambda *_: True)

    def step(model, data):
        data.time += dt
        data.qvel[0] = 0.5

    monkeypatch.setattr(mujoco, "mj_step", step)
    assert simulation.settle_model(model, data, definition.config) is None
    relax_steps = round(simulation.DAMPED_RELAX_SECONDS / dt)
    assert data.time == pytest.approx((5 + relax_steps) * dt)
    assert not data.qvel.any()


def test_damped_relaxation_stops_once_the_creature_rests(monkeypatch):
    definition = make_definition(
        "walking_x", settle_seconds=0.0, rest_seconds=0.04, max_settle_seconds=0.05
    )
    model, data = placed_walker(definition)
    dt = model.opt.timestep
    assert definition.config.rest_seconds == pytest.approx(4 * dt)
    monkeypatch.setattr(simulation, "has_floor_contact", lambda *_: True)

    def step(model, data):
        data.time += dt
        steps = round(data.time / dt)
        # Rocking through the timeout (step 5), still for good from step 8.
        data.qvel[0] = 0.5 if steps < 8 else 0.0
        data.qvel[1] = 1.0

    monkeypatch.setattr(mujoco, "mj_step", step)
    monkeypatch.setattr(
        simulation, "_at_rest", lambda model, data, *_: data.qvel[0] == 0.0
    )
    assert simulation.settle_model(model, data, definition.config) is None
    # Rest window of 4 steps, starting at step 8.
    assert data.time == pytest.approx(11 * dt)
    assert not data.qvel.any()


def test_jump_still_fails_a_creature_that_never_rests(monkeypatch):
    definition = make_definition(
        "walking_jump", settle_seconds=0.0, rest_seconds=0.01, max_settle_seconds=0.05
    )
    assert definition.config.require_rest is True
    model, data = placed_walker(definition)
    dt = model.opt.timestep

    def step(model, data):
        data.time += dt
        data.qvel[0] = 0.5

    monkeypatch.setattr(mujoco, "mj_step", step)
    assert "did not come to rest" in simulation.settle_model(model, data, definition.config)


# A rigid, motorless creature evolved by MAP-Elites (runs/qd_check): with a
# fixed 1 s settle it was still toppling when the episode began and rolled
# 1.7 m on its rounded parts, outscoring real walkers.
MOTORLESS_ROLLER = {
    "root": "body",
    "nodes": {
        "body": {
            "size": [
                0.20261977942133183,
                0.2,
                0.2
            ],
            "joint_type": "free",
            "recursive_limit": 1,
            "child_connections": [
                "connection_mut1_mut2_mut1",
                "connection_mut2"
            ],
            "orientation": [
                -0.6530214962834862,
                1.9904937331858719,
                6.991780283419956
            ],
            "shape": "box",
            "part": "body"
        },
        "node_mut1_mut1_mut1_mut1": {
            "size": [
                0.35691154187200297,
                0.04972037442028765,
                0.1728946480816112
            ],
            "joint_type": "fixed",
            "recursive_limit": 2,
            "child_connections": [],
            "orientation": [
                -76.68334208025229,
                -23.39606409946373,
                142.04393381360285
            ],
            "shape": "ellipsoid",
            "part": "body"
        },
        "node_mut3_mut1_mut1_mut1": {
            "size": [
                0.253100119792362,
                0.18595965020934574,
                0.18595965020934574
            ],
            "joint_type": "fixed",
            "recursive_limit": 6,
            "child_connections": [],
            "orientation": [
                89.79010681110128,
                -176.49953414297522,
                -153.37222607323594
            ],
            "shape": "cylinder",
            "part": "body"
        }
    },
    "connections": {
        "connection_mut1_mut2_mut1": {
            "child": "node_mut1_mut1_mut1_mut1",
            "axis": [
                -0.9938079232349014,
                0.9689456867451474,
                -0.5426055865362321
            ],
            "parent_face": "+z",
            "surface_uv": [
                0.25220282138596506,
                -0.3632109151217351
            ],
            "child_surface_uv": [
                -0.49395873399209034,
                1.0
            ],
            "symmetry": [
                "xy",
                "xz",
                "yz"
            ],
            "scale": 0.5676441606188203,
            "terminal_only": False,
            "motor_enabled": True,
            "motor_gear": 56.33342398325648,
            "ctrlrange": [
                -1.411983216016574,
                1.510432694266733
            ],
            "control_amp": 0.4700923618817619,
            "control_freq": 4.0,
            "control_phase": 0.938500152975064,
            "control_phase_depth_scale": -0.6223859251258661,
            "control_phase_order_scale": -0.3898801047414562,
            "neural_w1": [],
            "neural_b1": [],
            "neural_w2": [],
            "neural_b2": [],
            "neural_output_axes": [],
            "orientation": [
                29.929864684296973,
                -164.61635016765504,
                119.12539504297206
            ],
            "neural_eye_w1": []
        },
        "connection_mut2": {
            "child": "node_mut3_mut1_mut1_mut1",
            "axis": [
                -0.981622206821875,
                0.8998434585497226,
                -0.5426055865362321
            ],
            "parent_face": "+z",
            "surface_uv": [
                0.25220282138596506,
                -0.3632109151217351
            ],
            "child_surface_uv": [
                -0.489815082604753,
                0.9573943990594074
            ],
            "symmetry": [
                "xz",
                "yz"
            ],
            "scale": 0.5622917460304206,
            "terminal_only": True,
            "motor_enabled": True,
            "motor_gear": 52.69500707621578,
            "ctrlrange": [
                -1.251438099476415,
                1.510432694266733
            ],
            "control_amp": 0.4585807543106302,
            "control_freq": 4.0,
            "control_phase": 0.7390674673768867,
            "control_phase_depth_scale": -0.6223859251258661,
            "control_phase_order_scale": -0.3557528999706001,
            "neural_w1": [],
            "neural_b1": [],
            "neural_w2": [],
            "neural_b2": [],
            "neural_output_axes": [],
            "orientation": [
                41.59894614515312,
                -164.61635016765504,
                119.12539504297206
            ],
            "neural_eye_w1": []
        }
    },
    "control_mode": "sine",
    "global_control_freq": 0.9986436861883369
}


def test_motorless_roller_cannot_score_by_coasting(tmp_path):
    from dataclasses import dataclass
    import json

    from evc3d.evaluation import evaluate_task
    from evc3d.evolution_tasks import task_definition
    from evc3d.evolution_tasks.families import WalkingConfig
    from evc3d.genotype_io import load_genotype_from_json

    @dataclass(frozen=True)
    class FixedSettleConfig(WalkingConfig):
        forward_speed_weight: float = 1.0
        sideways_drift_weight: float = 0.1
        upright_weight: float = 0.0

    path = tmp_path / "roller.json"
    path.write_text(json.dumps(MOTORLESS_ROLLER))
    genotype = load_genotype_from_json(path)
    definition = task_definition("walking_x")
    fixed_settle = replace(definition, config_type=FixedSettleConfig, config=FixedSettleConfig())

    assert evaluate_task(genotype, fixed_settle).forward_distance > 1.0
    result = evaluate_task(genotype, definition)
    assert not result.build_failed, result.failure_reason
    assert abs(result.forward_distance) < 0.05
    assert result.fitness < 0.0
