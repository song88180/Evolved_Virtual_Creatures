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
