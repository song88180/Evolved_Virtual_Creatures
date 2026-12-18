"""Tests for evc3d.evaluation and task modules: scoring rules, task physics, metrics, and results."""

import dataclasses
from dataclasses import replace
import importlib
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from evc3d.control import apply_controller
from evc3d.evaluation import (
    INITIAL_FLOOR_OVERLAP_REASON,
    MAXIMUM_CREATURE_HEIGHT_REASON,
    WALKING_CENTER_HEIGHT_DROP_REASON,
    _run_episode,
    _creature_volume,
    evaluate_task,
    start_rule_failure,
)
import evc3d.evaluation as evaluation
from evc3d.evolution_tasks import load_task_definition, task_definition, task_names
from evc3d.evolution_tasks.flying_away import (
    FlyingAwayEvaluationConfig,
    FlyingAwayEvaluationResult,
    TASK_DEFINITION as FLYING_AWAY_TASK,
    _episode_fitness as flying_away_episode_fitness,
    fitness_callback as flying_away_fitness,
    TASK_ENVIRONMENT as FLYING_AWAY_ENVIRONMENT,
)
from evc3d.evolution_tasks.flying_x import (
    FlyingEvaluationConfig,
    FlyingEvaluationResult,
    TASK_DEFINITION as FLYING_X_TASK,
    _episode_fitness as flying_x_episode_fitness,
    fitness_callback as flying_x_fitness,
    TASK_ENVIRONMENT as FLYING_X_ENVIRONMENT,
)
from evc3d.evolution_tasks.config import (
    DEFAULT_ENVIRONMENT,
    EvaluationConfig,
    UNBOUNDED_LIMIT_FIELDS,
)
from evc3d.evolution_tasks.shared import (
    EvaluationResult,
    ResultField,
    TASK_REGISTRY,
    TaskDefinition,
)
from evc3d.evolution_tasks.swimming_away import (
    OriginDistanceEvaluationResult,
    SwimmingAwayEvaluationConfig,
    TASK_DEFINITION as SWIMMING_AWAY_TASK,
    fitness_callback as swimming_away_fitness,
    TASK_ENVIRONMENT as SWIMMING_AWAY_ENVIRONMENT,
)
from evc3d.evolution_tasks.swimming_target import (
    SwimmingTargetEvaluationConfig,
    SwimmingTargetEvaluationResult,
    TASK_ENVIRONMENT as SWIMMING_TARGET_ENVIRONMENT,
    fitness_callback as swimming_target_fitness,
)
from evc3d.evolution_tasks.walking_predator_prey import (
    WalkingPredatorPreyEvaluationConfig,
    WalkingPredatorPreyEvaluationResult,
    fitness_callback as chase_fitness,
)
from evc3d.evolution_tasks.walking_cube import (
    WalkingCubeEvaluationConfig,
    WalkingCubeEvaluationResult,
    fitness_callback as walking_cube_fitness,
)
from evc3d.evolution_tasks.walking_jump import (
    WalkingJumpEvaluationConfig,
    WalkingJumpEvaluationResult,
    TASK_ENVIRONMENT as WALKING_JUMP_ENVIRONMENT,
    fitness_callback as walking_jump_fitness,
)
from evc3d.evolution_tasks.walking_target import (
    WalkingTargetEvaluationConfig,
    WalkingTargetEvaluationResult,
    TASK_ENVIRONMENT as WALKING_TARGET_ENVIRONMENT,
    fitness_callback as walking_target_fitness,
)
from evc3d.evolution_tasks.swimming_x import (
    SwimmingEvaluationConfig,
    SwimmingEvaluationResult,
    TASK_DEFINITION as SWIMMING_X_TASK,
    fitness_callback as swimming_x_fitness,
    TASK_ENVIRONMENT as SWIMMING_X_ENVIRONMENT,
)
from evc3d.evolution_tasks.walking_away import (
    WalkingAwayEvaluationConfig,
    WalkingAwayEvaluationResult,
    TASK_DEFINITION as WALKING_AWAY_TASK,
    fitness_callback as walking_away_fitness,
    TASK_ENVIRONMENT as WALKING_AWAY_ENVIRONMENT,
)
from evc3d.evolution_tasks.walking_x import (
    WalkingEvaluationConfig,
    WalkingEvaluationResult,
    TASK_DEFINITION as WALKING_X_TASK,
    fitness_callback as walking_x_fitness,
    TASK_ENVIRONMENT as WALKING_X_ENVIRONMENT,
)
from evc3d.genotype_io import build_genotype, load_genotype_from_json
from evc3d.phenotype import PhenotypeBuilder
from evc3d.simulation import (
    NUMERICAL_INSTABILITY_REASON,
    has_nonparent_self_collision,
    simulation_failure_reason,
    start_episode,
)
from helpers import make_definition, GENOTYPE_PATH, creature_geom_ids, placed_walker


def _reject_initialization(_model, _data, _config):
    return "custom initialization rejected model"


def _collision_enabled(model, first_geom, second_geom):
    return bool(
        model.geom_contype[first_geom] & model.geom_conaffinity[second_geom]
        or model.geom_contype[second_geom] & model.geom_conaffinity[first_geom]
    )


def _direct_parent_and_nonparent_pairs(model):
    geom_ids = creature_geom_ids(model)
    parent_pair = None
    nonparent_pair = None
    for index, first_geom in enumerate(geom_ids):
        first_body = model.geom_bodyid[first_geom]
        for second_geom in geom_ids[index + 1:]:
            second_body = model.geom_bodyid[second_geom]
            directly_related = (
                model.body_parentid[first_body] == second_body
                or model.body_parentid[second_body] == first_body
            )
            if directly_related and parent_pair is None:
                parent_pair = (first_geom, second_geom)
            elif not directly_related and nonparent_pair is None:
                nonparent_pair = (first_geom, second_geom)
    assert parent_pair is not None
    assert nonparent_pair is not None
    return parent_pair, nonparent_pair


def _single_motor_genotype(motor_gear):
    return build_genotype(
        root="body",
        spec={
            "body": {
                "size": (0.2, 0.1, 0.1),
                "joint_type": "free",
                "children": [{
                    "child": "limb",
                    "axis": (0, 1, 0),
                    "motor_gear": motor_gear,
                    "control_amp": 0.1,
                    "control_freq": 0.0,
                    "control_phase": math.pi / 2.0,
                }],
            },
            "limb": {"size": (0.1, 0.05, 0.05), "joint_type": "hinge"},
        },
        control_mode="sine",
    )


def _neural_single_motor_model(neural_b2):
    genotype = build_genotype(
        root="body",
        spec={
            "body": {
                "size": (0.2, 0.1, 0.1),
                "joint_type": "free",
                "children": [{
                    "child": "limb",
                    "axis": (0, 1, 0),
                    "ctrlrange": (-2.0, 2.0),
                    "neural_b2": neural_b2,
                }],
            },
            "limb": {"size": (0.1, 0.05, 0.05), "joint_type": "hinge"},
        },
    )
    builder = PhenotypeBuilder(genotype, make_definition(max_body_count=10))
    model = mujoco.MjModel.from_xml_string(builder.build())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, builder


@pytest.mark.parametrize(
    "kwargs, message",
    (
        ({"timestep": 0.0}, "timestep"),
        ({"fluid_density": -1.0}, "fluid_density"),
        ({"fluid_viscosity": -1.0}, "fluid_viscosity"),
        ({"fluid_coef": (1.0, 2.0)}, "fluid_coef"),
        ({"body_friction": (1.0, 2.0)}, "body_friction"),
        ({"initial_floor_clearance": -1.0}, "initial_floor_clearance"),
        ({"max_motor_effort": 0.0}, "max_motor_effort"),
        ({"max_motor_effort": math.inf}, "max_motor_effort"),
        ({"max_motor_effort": math.nan}, "max_motor_effort"),
    ),
)
def test_environment_rejects_invalid_physics_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        replace(DEFAULT_ENVIRONMENT, **kwargs)


def test_task_registry_covers_every_task_and_config():
    expected = {
        "swimming_x": (
            SwimmingEvaluationConfig,
            SwimmingEvaluationResult,
            swimming_x_fitness,
            SWIMMING_X_ENVIRONMENT,
        ),
        "swimming_away": (
            SwimmingAwayEvaluationConfig,
            OriginDistanceEvaluationResult,
            swimming_away_fitness,
            SWIMMING_AWAY_ENVIRONMENT,
        ),
        "swimming_target": (
            SwimmingTargetEvaluationConfig,
            SwimmingTargetEvaluationResult,
            swimming_target_fitness,
            SWIMMING_TARGET_ENVIRONMENT,
        ),
        "walking_x": (
            WalkingEvaluationConfig,
            WalkingEvaluationResult,
            walking_x_fitness,
            WALKING_X_ENVIRONMENT,
        ),
        "walking_away": (
            WalkingAwayEvaluationConfig,
            WalkingAwayEvaluationResult,
            walking_away_fitness,
            WALKING_AWAY_ENVIRONMENT,
        ),
        "walking_jump": (
            WalkingJumpEvaluationConfig,
            WalkingJumpEvaluationResult,
            walking_jump_fitness,
            WALKING_JUMP_ENVIRONMENT,
        ),
        "walking_target": (
            WalkingTargetEvaluationConfig,
            WalkingTargetEvaluationResult,
            walking_target_fitness,
            WALKING_TARGET_ENVIRONMENT,
        ),
        "flying_x": (
            FlyingEvaluationConfig,
            FlyingEvaluationResult,
            flying_x_fitness,
            FLYING_X_ENVIRONMENT,
        ),
        "flying_away": (
            FlyingAwayEvaluationConfig,
            FlyingAwayEvaluationResult,
            flying_away_fitness,
            FLYING_AWAY_ENVIRONMENT,
        ),
        "walking_predator_prey": (
            WalkingPredatorPreyEvaluationConfig,
            WalkingPredatorPreyEvaluationResult,
            chase_fitness,
            task_definition("walking_predator_prey").environment,
        ),
        "walking_cube": (
            WalkingCubeEvaluationConfig,
            WalkingCubeEvaluationResult,
            walking_cube_fitness,
            task_definition("walking_cube").environment,
        ),
    }

    assert set(task_names()) == set(expected)
    for task, (config_type, result_type, fitness_callback, environment) in expected.items():
        definition = TASK_REGISTRY[task]
        assert definition.config_type is config_type
        assert definition.result_type is result_type
        assert definition.fitness_callback is fitness_callback
        assert callable(definition.failed_task_callback)
        assert isinstance(definition.rollout_policy.passive_baseline, bool)
        assert isinstance(definition.rollout_policy.track_floor_contact, bool)
        assert definition.environment is environment
        assert definition.name == task

    with pytest.raises(KeyError):
        task_definition("unknown_task")


def test_shared_evaluation_engine_has_no_task_specific_airborne_terms():
    source = Path(evaluation.__file__).read_text()
    assert "fl" + "y" not in source.lower()


def test_evaluation_module_lazily_loads_builtin_tasks():
    script = (
        "import evc3d.evolution_tasks as tasks; "
        "from evc3d.evolution_tasks import shared; "
        "assert not shared.TASK_REGISTRY; "
        "assert tasks.task_names() == "
        "('swimming_x', 'swimming_away', 'swimming_target', 'walking_x', "
        "'walking_away', 'walking_jump', 'walking_target', "
        "'flying_x', 'flying_away', 'walking_cube', 'walking_predator_prey')"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_evolution_tasks_package_import_has_no_registration_side_effect():
    script = (
        "import importlib; "
        "import evc3d.evaluation; "
        "from evc3d.evolution_tasks import shared; "
        "importlib.import_module('evc3d.evolution_tasks'); "
        "assert not shared.TASK_REGISTRY"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    "task",
    (
        "swimming_x",
        "swimming_away",
        "swimming_target",
        "walking_x",
        "walking_away",
        "walking_jump",
        "walking_target",
        "flying_x",
        "flying_away",
        "walking_cube",
        "walking_predator_prey",
    ),
)
def test_task_module_import_does_not_import_evaluation_engine(task):
    script = (
        "import importlib, sys; "
        f"importlib.import_module('evc3d.evolution_tasks.{task}'); "
        "assert 'evc3d.evaluation' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    "imports",
    (
        "import evc3d.evaluation; "
        "import evc3d.evolution_tasks.shared",
        "import evc3d.evolution_tasks.shared; "
        "import evc3d.evaluation",
    ),
)
def test_evaluation_and_shared_import_cleanly_in_either_order(imports):
    script = (
        f"{imports}; "
        "import evc3d.evaluation as evaluation; "
        "from evc3d.evolution_tasks import shared; "
        "assert not hasattr(evaluation, 'EvaluationConfig'); "
        "assert not hasattr(evaluation, 'ResultField'); "
        "assert not hasattr(evaluation, 'TaskDefinition'); "
        "assert not hasattr(evaluation, 'TASK_REGISTRY'); "
        "assert not hasattr(evaluation, 'DISALLOWED_COLLISION_REASON'); "
        "assert shared.EvaluationConfig; assert shared.ResultField; "
        "assert shared.TaskDefinition; assert shared.TASK_REGISTRY == {}"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_load_task_definition_matches_task_to_module_filename():
    definition = load_task_definition("swimming_x")
    module = importlib.import_module(
        "evc3d.evolution_tasks.swimming_x"
    )
    assert definition is module.TASK_DEFINITION
    assert isinstance(definition, TaskDefinition)
    assert isinstance(definition.result_fields[0], ResultField)
    assert EvaluationConfig.__module__.endswith("evolution_tasks.config")
    assert load_task_definition("swimming_x") is definition

    for invalid_task in ("turn-around", "tasks.walking_x", "../walking_x", "_shared"):
        with pytest.raises(KeyError, match="Unknown task"):
            load_task_definition(invalid_task)


def test_away_tasks_have_task_specific_result_types():
    assert WalkingAwayEvaluationResult is not WalkingEvaluationResult
    assert FlyingAwayEvaluationResult is not FlyingEvaluationResult


@pytest.mark.parametrize(
    "config_type",
    (
        SwimmingEvaluationConfig,
        SwimmingAwayEvaluationConfig,
        WalkingEvaluationConfig,
        WalkingAwayEvaluationConfig,
        FlyingEvaluationConfig,
        FlyingAwayEvaluationConfig,
    ),
)
def test_task_configs_reuse_shared_evaluation_config(config_type):
    assert issubclass(config_type, EvaluationConfig)
    assert not hasattr(config_type(), "environment")
    assert task_definition(config_type.__module__.rsplit(".", 1)[-1]).environment is not None


@pytest.mark.parametrize(
    "result_type",
    (
        SwimmingEvaluationResult,
        OriginDistanceEvaluationResult,
        WalkingEvaluationResult,
        WalkingAwayEvaluationResult,
        FlyingEvaluationResult,
        FlyingAwayEvaluationResult,
    ),
)
def test_task_results_reuse_shared_evaluation_result(result_type):
    assert issubclass(result_type, EvaluationResult)


def test_task_physics_settings_are_distinct():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    swimming = ET.fromstring(
        PhenotypeBuilder(
            genotype,
            make_definition(
                max_body_count=500, environment=SWIMMING_X_ENVIRONMENT,
            ),
        ).build()
    )
    walking = ET.fromstring(
        PhenotypeBuilder(genotype, make_definition(max_body_count=500, environment=WALKING_X_ENVIRONMENT)).build()
    )
    swimming_away = ET.fromstring(
        PhenotypeBuilder(
            genotype,
            make_definition(
                max_body_count=500, environment=SWIMMING_AWAY_ENVIRONMENT,
            ),
        ).build()
    )
    walking_away = ET.fromstring(
        PhenotypeBuilder(genotype, make_definition(max_body_count=500, environment=WALKING_AWAY_ENVIRONMENT)).build()
    )
    flying = ET.fromstring(
        PhenotypeBuilder(genotype, make_definition(max_body_count=500, environment=FLYING_X_ENVIRONMENT)).build()
    )
    flying_away = ET.fromstring(
        PhenotypeBuilder(genotype, make_definition(max_body_count=500, environment=FLYING_AWAY_ENVIRONMENT)).build()
    )

    swimming_option = swimming.find("option")
    walking_option = walking.find("option")
    swimming_away_option = swimming_away.find("option")
    walking_away_option = walking_away.find("option")
    flying_option = flying.find("option")
    flying_away_option = flying_away.find("option")
    assert swimming_option is not None and walking_option is not None
    assert swimming_away_option is not None and walking_away_option is not None
    assert flying_option is not None and flying_away_option is not None
    assert swimming_option.get("gravity") == "0 0 0"
    assert swimming_option.get("density") == "1000"
    assert swimming_away_option.get("gravity") == "0 0 0"
    assert swimming_away_option.get("density") == "1000"
    assert walking_away_option.get("gravity") == "0 0 -9.81"
    assert walking_away_option.get("density") == "0"
    assert walking_option.get("gravity") == "0 0 -9.81"
    assert walking_option.get("density") == "0"
    assert walking_option.get("viscosity") == "0"
    assert flying_option.get("gravity") == "0 0 -9.81"
    assert flying_option.get("density") == "1.225"
    assert flying_option.get("viscosity") == "1.8e-05"
    assert flying_away_option.get("gravity") == "0 0 -9.81"
    assert flying_away_option.get("density") == "1.225"
    assert flying_away_option.get("viscosity") == "1.8e-05"

    swimming_geom = swimming.find("./default/geom")
    walking_geom = walking.find("./default/geom")
    flying_geom = flying.find("./default/geom")
    assert swimming_geom is not None and walking_geom is not None
    assert flying_geom is not None
    assert flying_geom.get("fluidshape") == "ellipsoid"
    assert flying_geom.get("fluidcoef") == "0.5 0.25 1.5 1.0 1.0"
    assert swimming_geom.get("contype") == "0"
    assert walking_geom.get("contype") == "2"
    assert walking_geom.get("conaffinity") == "1"
    walking_floor = walking.find("./worldbody/geom[@name=\"floor\"]")
    assert walking_floor is not None
    checker = walking.find("./asset/texture[@name=\"floor_checker\"]")
    floor_material = walking.find("./asset/material[@name=\"floor_material\"]")
    assert checker is not None
    assert checker.get("builtin") == "checker"
    assert checker.get("rgb1") == "0.172549 0.286275 0.521569"
    assert checker.get("rgb2") == "0.250980 0.458824 0.784314"
    assert floor_material is not None
    assert floor_material.get("texture") == "floor_checker"
    assert floor_material.get("reflectance") == "0"
    assert walking_floor.get("material") == "floor_material"
    creature_geom = walking.find("./worldbody/body/geom")
    assert creature_geom is not None
    assert creature_geom.get("rgba") == "0.933333 0.603922 0.301961 1"
    assert walking_floor.get("contype") == "1"
    assert walking_floor.get("conaffinity") == "2"
    flying_floor = flying.find('./worldbody/geom[@name="floor"]')
    assert flying_floor is not None
    assert flying_floor.get("contype") == "1"
    assert flying_floor.get("conaffinity") == "2"


def test_flying_fluid_settings_compile_in_mujoco():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    mjcf = PhenotypeBuilder(
        genotype,
        make_definition(
            max_body_count=500, environment=FLYING_X_ENVIRONMENT,
        ),
    ).build()
    model = mujoco.MjModel.from_xml_string(mjcf)

    assert model.opt.density == pytest.approx(1.225)
    assert model.opt.viscosity == pytest.approx(0.000018)


def test_flying_fluid_settings_can_be_overridden():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    root = ET.fromstring(
        PhenotypeBuilder(
            genotype,
            make_definition(
                max_body_count=500,
                environment=replace(
                    FLYING_X_ENVIRONMENT, fluid_density=0.9,
                    fluid_viscosity=0.00002, fluid_shape="none",
                    fluid_coef=(0.1, 0.2, 0.3, 0.4, 0.5),
                ),
            ),
        ).build()
    )
    option = root.find("option")
    default_geom = root.find("./default/geom")

    assert option is not None
    assert option.get("density") == "0.9"
    assert option.get("viscosity") == "2e-05"
    assert default_geom is not None
    assert default_geom.get("fluidshape") == "none"
    assert default_geom.get("fluidcoef") == "0.1 0.2 0.3 0.4 0.5"


def test_self_collision_masks_and_parent_filtering():
    genotype = load_genotype_from_json(GENOTYPE_PATH)

    walking_without_self_collision = mujoco.MjModel.from_xml_string(
        PhenotypeBuilder(
            genotype,
            make_definition(
                max_body_count=500,
                environment=WALKING_X_ENVIRONMENT,
                self_collision=False,
            ),
        ).build()
    )
    floor_id = mujoco.mj_name2id(
        walking_without_self_collision, mujoco.mjtObj.mjOBJ_GEOM, "floor"
    )
    creature_geom = creature_geom_ids(walking_without_self_collision)[0]
    _, nonparent_pair = _direct_parent_and_nonparent_pairs(
        walking_without_self_collision
    )
    assert _collision_enabled(
        walking_without_self_collision, floor_id, creature_geom
    )
    assert not _collision_enabled(
        walking_without_self_collision, *nonparent_pair
    )

    walking_with_self_collision = mujoco.MjModel.from_xml_string(
        PhenotypeBuilder(
            genotype,
            make_definition(
                max_body_count=500,
                environment=WALKING_X_ENVIRONMENT,
                self_collision=True,
            ),
        ).build()
    )
    parent_pair, nonparent_pair = _direct_parent_and_nonparent_pairs(
        walking_with_self_collision
    )
    assert _collision_enabled(walking_with_self_collision, *parent_pair)
    assert _collision_enabled(walking_with_self_collision, *nonparent_pair)
    assert not (
        walking_with_self_collision.opt.disableflags
        & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    )

    swimming_with_self_collision = mujoco.MjModel.from_xml_string(
        PhenotypeBuilder(
            genotype,
            make_definition(
                max_body_count=500,
                environment=SWIMMING_X_ENVIRONMENT,
                self_collision=True,
            ),
        ).build()
    )
    floor_id = mujoco.mj_name2id(
        swimming_with_self_collision, mujoco.mjtObj.mjOBJ_GEOM, "floor"
    )
    creature_geom = creature_geom_ids(swimming_with_self_collision)[0]
    _, nonparent_pair = _direct_parent_and_nonparent_pairs(
        swimming_with_self_collision
    )
    assert not _collision_enabled(
        swimming_with_self_collision, floor_id, creature_geom
    )
    assert _collision_enabled(swimming_with_self_collision, *nonparent_pair)


def test_evaluate_task_overrides_do_not_modify_definition():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    original_config = WALKING_X_TASK.config
    original_environment = WALKING_X_TASK.environment
    override_environment = replace(original_environment, gravity=-1.0)

    evaluate_task(
        genotype,
        WALKING_X_TASK,
        WalkingEvaluationConfig(episode_seconds=0.02, settle_seconds=0.0),
        override_environment,
    )

    assert WALKING_X_TASK.config is original_config
    assert WALKING_X_TASK.environment is original_environment


def test_both_tasks_return_finite_results():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    swimming = evaluate_task(
        genotype, SWIMMING_X_TASK, SwimmingEvaluationConfig(episode_seconds=0.02)
    )
    walking = evaluate_task(
        genotype,
        WALKING_X_TASK,
        WalkingEvaluationConfig(episode_seconds=0.02, settle_seconds=0.02),
    )
    swimming_away = evaluate_task(
        genotype,
        SWIMMING_AWAY_TASK,
        SwimmingAwayEvaluationConfig(episode_seconds=0.02),
    )
    walking_away = evaluate_task(
        genotype,
        WALKING_AWAY_TASK,
        WalkingAwayEvaluationConfig(episode_seconds=0.02, settle_seconds=0.02),
    )
    flying = evaluate_task(
        genotype, FLYING_X_TASK, FlyingEvaluationConfig(episode_seconds=0.02)
    )
    flying_away = evaluate_task(
        genotype, FLYING_AWAY_TASK, FlyingAwayEvaluationConfig(episode_seconds=0.02)
    )
    assert not swimming.build_failed
    assert not walking.build_failed
    assert not swimming_away.build_failed
    assert not walking_away.build_failed
    assert not flying.build_failed
    assert not flying_away.build_failed
    assert swimming.simulated_seconds == 0.02
    assert walking.simulated_seconds == 0.02
    assert swimming_away.simulated_seconds == 0.02
    assert walking_away.simulated_seconds == 0.02
    assert flying.simulated_seconds == 0.02
    assert flying_away.simulated_seconds == 0.02
    assert swimming_away.origin_distance >= 0.0
    assert swimming_away.average_origin_speed >= 0.0
    assert walking_away.origin_distance >= 0.0
    assert walking_away.average_origin_speed >= 0.0
    assert walking.mean_upright_error >= 0.0
    assert walking.height_loss >= 0.0
    assert walking_away.mean_upright_error >= 0.0
    assert walking_away.height_loss >= 0.0
    assert flying.height_loss >= 0.0
    assert flying_away.height_loss >= 0.0
    assert flying_away.origin_distance >= 0.0


def test_controlled_episode_can_measure_horizontal_origin_distance():
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.5" gravity="0 0 0"/>
          <worldbody>
            <body name="root">
              <freejoint/>
              <geom type="sphere" size="0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    config = WalkingAwayEvaluationConfig(episode_seconds=1.0)

    class Builder:
        actuator_controllers = []
        brain_spec = None
        eyes = []

    data = mujoco.MjData(model)
    data.qvel[:3] = (3.0, 4.0, 12.0)
    horizontal_metrics = _run_episode(
        model,
        data,
        Builder(),
        config,
        policy=WALKING_AWAY_TASK.rollout_policy,
    )

    data = mujoco.MjData(model)
    data.qvel[:3] = (3.0, 4.0, 12.0)
    spatial_metrics = _run_episode(model, data, Builder(), config)

    assert not isinstance(horizontal_metrics, str)
    assert not isinstance(spatial_metrics, str)
    assert horizontal_metrics["origin_distance"] == pytest.approx(2.5)
    assert horizontal_metrics["average_origin_speed"] == pytest.approx(2.5)
    assert spatial_metrics["origin_distance"] == pytest.approx(6.5)


def test_controlled_episode_reports_drift_speeds(monkeypatch):
    from evc3d import evaluation

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.5" gravity="0 0 0"/>
          <worldbody>
            <body name="root">
              <freejoint/>
              <geom type="sphere" size="0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )

    class Builder:
        actuator_controllers = []
        brain_spec = None
        eyes = []

    centers = iter([np.array((0.0, 0.0, 0.0)), np.array((0.0, 8.0, 12.0))])
    monkeypatch.setattr(
        evaluation,
        "_creature_center_of_mass",
        lambda *_args: next(centers),
    )
    metrics = _run_episode(
        model,
        mujoco.MjData(model),
        Builder(),
        SwimmingEvaluationConfig(episode_seconds=2.0),
    )

    assert not isinstance(metrics, str)
    assert metrics["sideways_drift_speed"] == pytest.approx(4.0)
    assert metrics["vertical_drift_speed"] == pytest.approx(6.0)


def test_controlled_episode_initializes_center_of_mass_before_scoring():
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.5" gravity="0 0 0"/>
          <worldbody>
            <body name="root">
              <freejoint/>
              <geom type="sphere" size="0.1"/>
              <body name="offset" pos="100 0 0">
                <geom type="sphere" size="0.1"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
    )

    class Builder:
        actuator_controllers = []
        brain_spec = None
        eyes = []

    metrics = _run_episode(
        model,
        mujoco.MjData(model),
        Builder(),
        SwimmingEvaluationConfig(episode_seconds=1.0),
    )

    assert not isinstance(metrics, str)
    assert metrics["origin_distance"] == pytest.approx(0.0)
    assert metrics["forward_distance"] == pytest.approx(0.0)
    assert metrics["vertical_drift_speed"] == pytest.approx(0.0)


def test_controlled_episode_uses_center_of_mass_for_distance(monkeypatch):
    from evc3d import evaluation

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.5" gravity="0 0 0"/>
          <worldbody>
            <body name="root">
              <freejoint/>
              <geom type="sphere" size="0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )

    class Builder:
        actuator_controllers = []
        brain_spec = None
        eyes = []

    centers = iter([
        np.array((1.0, 2.0, 3.0)),
        np.array((4.0, 6.0, 15.0)),
        np.array((1.0, 2.0, 3.0)),
        np.array((4.0, 6.0, 15.0)),
    ])
    monkeypatch.setattr(
        evaluation,
        "_creature_center_of_mass",
        lambda *_args: next(centers),
    )

    horizontal_metrics = _run_episode(
        model,
        mujoco.MjData(model),
        Builder(),
        WalkingAwayEvaluationConfig(episode_seconds=1.0),
        policy=WALKING_AWAY_TASK.rollout_policy,
    )
    spatial_metrics = _run_episode(
        model,
        mujoco.MjData(model),
        Builder(),
        SwimmingEvaluationConfig(episode_seconds=1.0),
    )

    assert not isinstance(horizontal_metrics, str)
    assert not isinstance(spatial_metrics, str)
    assert horizontal_metrics["forward_distance"] == pytest.approx(3.0)
    assert horizontal_metrics["origin_distance"] == pytest.approx(5.0)
    assert horizontal_metrics["average_origin_speed"] == pytest.approx(5.0)
    assert spatial_metrics["origin_distance"] == pytest.approx(13.0)
    assert spatial_metrics["vertical_drift_speed"] == pytest.approx(12.0)


def test_controlled_episode_penalizes_center_of_mass_height_loss(monkeypatch):
    from evc3d import evaluation

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.5" gravity="0 0 0"/>
          <worldbody>
            <body name="root">
              <freejoint/>
              <geom type="sphere" size="0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )

    class Builder:
        actuator_controllers = []
        brain_spec = None
        eyes = []

    centers = iter([np.array((0.0, 0.0, 2.0)), np.array((0.0, 0.0, 1.25))])
    monkeypatch.setattr(
        evaluation,
        "_creature_center_of_mass",
        lambda *_args: next(centers),
    )

    metrics = _run_episode(
        model,
        mujoco.MjData(model),
        Builder(),
        WalkingEvaluationConfig(
            episode_seconds=0.5,
            min_center_height_fraction=0.5,
        ),
        root_body_name="root",
    )

    assert not isinstance(metrics, str)
    assert metrics["height_loss"] == pytest.approx(0.75)


def test_controlled_episode_rejects_large_center_of_mass_drop(monkeypatch):
    from evc3d import evaluation

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.5" gravity="0 0 0"/>
          <worldbody>
            <body name="root">
              <freejoint/>
              <geom type="sphere" size="0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )

    class Builder:
        actuator_controllers = []
        brain_spec = None
        eyes = []

    centers = iter([np.array((0.0, 0.0, 2.0)), np.array((0.0, 0.0, 0.9))])
    monkeypatch.setattr(
        evaluation,
        "_creature_center_of_mass",
        lambda *_args: next(centers),
    )

    result = _run_episode(
        model,
        mujoco.MjData(model),
        Builder(),
        WalkingEvaluationConfig(
            episode_seconds=0.5,
            min_center_height_fraction=0.5,
        ),
        root_body_name="root",
    )

    assert result == WALKING_CENTER_HEIGHT_DROP_REASON


def test_walking_rejects_creature_above_maximum_height():
    genotype = build_genotype(
        root="body",
        spec={
            "body": {
                "size": (0.1, 0.1, 6.0),
                "joint_type": "free",
            }
        },
    )

    result = evaluate_task(
        genotype,
        WALKING_X_TASK,
        WalkingEvaluationConfig(
            episode_seconds=0.02,
            settle_seconds=0.0,
            max_creature_height=10.0,
            max_volume=10.0,
        ),
    )

    assert result.fitness == -1_000.0
    assert result.build_failed
    assert result.failure_reason is not None
    assert MAXIMUM_CREATURE_HEIGHT_REASON in result.failure_reason


def test_walking_upright_error_penalty_is_optional(monkeypatch):
    from evc3d import evaluation

    genotype = build_genotype(
        root="body",
        spec={"body": {"size": (0.1, 0.1, 0.1), "joint_type": "free"}},
    )
    metrics = {
        "origin_distance": 0.0,
        "average_origin_speed": 0.0,
        "forward_distance": 0.0,
        "average_forward_speed": 0.0,
        "sideways_drift_speed": 0.0,
        "vertical_drift_speed": 0.0,
        "height_loss": 0.0,
        "control_energy": 0.0,
        "mean_angular_speed": 0.0,
        "mean_upright_error": 2.0,
        "simulated_seconds": 1.0,
        "actuator_count": 0,
        "body_count": 0,
        "total_volume": 0.0,
    }

    monkeypatch.setattr(evaluation, "_build_model", lambda *_args: (object(), type("Data", (), {})(), SimpleNamespace(root_body_name="body_1")))
    monkeypatch.setattr(evaluation, "start_episode", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(evaluation, "_walking_height_failure_reason", lambda *_args: None)
    monkeypatch.setattr(evaluation, "_run_episode", lambda *_args, **_kwargs: metrics)

    default_result = evaluate_task(
        genotype,
        WALKING_X_TASK,
        WalkingEvaluationConfig(volume_penalty_cutoff=0.0),
    )
    enabled_result = evaluate_task(
        genotype,
        WALKING_X_TASK,
        WalkingEvaluationConfig(
            upright_weight=evaluation.DEFAULT_UPRIGHT_ERROR_WEIGHT,
            volume_penalty_cutoff=0.0,
        ),
    )

    assert default_result.fitness == pytest.approx(0.0)
    assert enabled_result.fitness == pytest.approx(
        -evaluation.DEFAULT_UPRIGHT_ERROR_WEIGHT * metrics["mean_upright_error"]
    )


def test_walking_away_fitness_uses_average_origin_speed(monkeypatch):
    from evc3d import evaluation

    genotype = build_genotype(
        root="body",
        spec={"body": {"size": (0.1, 0.1, 0.1), "joint_type": "free"}},
    )
    metrics = {
        "origin_distance": 20.0,
        "average_origin_speed": 2.0,
        "forward_distance": 0.0,
        "average_forward_speed": 0.0,
        "sideways_drift_speed": 0.0,
        "vertical_drift_speed": 0.0,
        "height_loss": 0.0,
        "control_energy": 0.0,
        "mean_angular_speed": 0.0,
        "mean_upright_error": 0.0,
        "simulated_seconds": 10.0,
        "actuator_count": 0,
        "body_count": 0,
        "total_volume": 0.0,
    }

    monkeypatch.setattr(evaluation, "_build_model", lambda *_args: (object(), type("Data", (), {})(), SimpleNamespace(root_body_name="body_1")))
    monkeypatch.setattr(evaluation, "start_episode", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(evaluation, "_walking_height_failure_reason", lambda *_args: None)
    monkeypatch.setattr(evaluation, "_run_episode", lambda *_args, **_kwargs: metrics)

    result = evaluate_task(
        genotype,
        WALKING_AWAY_TASK,
        WalkingAwayEvaluationConfig(volume_penalty_cutoff=0.0),
    )

    assert result.fitness == pytest.approx(2.0)


def test_flying_speed_is_measured_before_first_ground_contact():
    genotype = build_genotype(
        root="body",
        spec={
            "body": {
                "size": (0.1, 0.1, 0.1),
                "joint_type": "free",
            }
        },
    )
    config = FlyingAwayEvaluationConfig(episode_seconds=3.0)
    environment = replace(
        FLYING_AWAY_TASK.environment,
        fluid_density=0.0,
        fluid_viscosity=0.0,
    )
    builder = PhenotypeBuilder(
        genotype,
        make_definition(
            max_body_count=config.max_body_count,
            environment=environment,
        ),
    )
    model = mujoco.MjModel.from_xml_string(builder.build())
    data = mujoco.MjData(model)

    assert start_episode(
        model, data, config, environment, start_check=start_rule_failure
    ) is None
    data.qvel[0] = 10.0

    metrics = _run_episode(
        model,
        data,
        builder,
        config,
        FLYING_AWAY_TASK.rollout_policy,
    )

    assert not isinstance(metrics, str)
    assert metrics["first_ground_contact_time"] is not None
    assert metrics["simulated_seconds"] == pytest.approx(config.episode_seconds)
    assert metrics["origin_distance"] > 0.0
    assert metrics["average_origin_speed"] == pytest.approx(
        metrics["origin_distance"] / metrics["first_ground_contact_time"]
    )
    assert metrics["simulated_seconds"] > metrics["first_ground_contact_time"]
    assert metrics["average_origin_speed"] > (
        metrics["origin_distance"] / metrics["simulated_seconds"]
    )


def test_flying_precontact_speed_uses_center_of_mass(monkeypatch):
    from evc3d import evaluation

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.5" gravity="0 0 0"/>
          <worldbody>
            <geom name="floor" type="plane" size="5 5 0.1"/>
            <body name="root">
              <freejoint/>
              <geom type="sphere" size="0.1" pos="0 0 1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )

    class Builder:
        actuator_controllers = []
        brain_spec = None
        eyes = []

    centers = iter([
        np.array((0.0, 0.0, 10.0)),
        np.array((3.0, 4.0, 8.0)),
        np.array((100.0, 100.0, 0.0)),
    ])
    floor_contacts = iter([False, True])
    monkeypatch.setattr(
        evaluation,
        "_creature_center_of_mass",
        lambda *_args: next(centers),
    )
    monkeypatch.setattr(
        evaluation,
        "has_floor_contact",
        lambda *_args: next(floor_contacts),
    )

    config = FlyingAwayEvaluationConfig(episode_seconds=1.0)
    metrics = _run_episode(
        model,
        mujoco.MjData(model),
        Builder(),
        config,
        FLYING_AWAY_TASK.rollout_policy,
    )

    assert not isinstance(metrics, str)
    assert metrics["first_ground_contact_time"] == pytest.approx(0.5)
    assert metrics["origin_distance"] == pytest.approx(5.0)
    assert metrics["average_origin_speed"] == pytest.approx(10.0)
    assert metrics["forward_distance"] == pytest.approx(3.0)
    assert metrics["height_loss"] == pytest.approx(10.0)


def test_generic_initialization_runs_environment_callback():
    genotype = build_genotype(
        root="body",
        spec={"body": {"size": (0.1, 0.1, 0.1), "joint_type": "free"}},
    )
    environment = replace(
        SWIMMING_X_ENVIRONMENT,
        initialization_callback=_reject_initialization,
    )
    custom_definition = replace(SWIMMING_X_TASK, environment=environment)
    config = SwimmingEvaluationConfig()
    builder = PhenotypeBuilder(genotype, make_definition(max_body_count=500, environment=environment))
    model = mujoco.MjModel.from_xml_string(builder.build())

    assert start_episode(
        model, mujoco.MjData(model), config, environment, start_check=start_rule_failure
    ) == (
        "custom initialization rejected model"
    )


def test_shared_evaluator_initializes_swimming_tasks():
    environment = replace(
        SWIMMING_X_ENVIRONMENT,
        initialization_callback=_reject_initialization,
    )
    custom_definition = replace(SWIMMING_X_TASK, environment=environment)
    result = evaluate_task(
        load_genotype_from_json("examples/single_root.json"),
        custom_definition,
        SwimmingEvaluationConfig(),
    )

    assert result.fitness == -1_000.0
    assert result.build_failed
    assert result.failure_reason == "custom initialization rejected model"


def test_initial_floor_overlap_assigns_low_fitness(monkeypatch):
    from evc3d import evaluation

    monkeypatch.setattr(evaluation, "has_floor_penetration", lambda *_args: True)
    result = evaluate_task(
        load_genotype_from_json("examples/single_root.json"),
        WALKING_X_TASK,
        WalkingEvaluationConfig(episode_seconds=0.02, settle_seconds=0.0),
    )

    assert result.fitness == -1_000.0
    assert result.build_failed
    assert result.failure_reason == INITIAL_FLOOR_OVERLAP_REASON


@pytest.mark.parametrize(
    ("policy", "penetrates", "touches", "rejected"),
    [
        ("allow", True, True, False),
        ("no_penetration", False, True, False),
        ("no_penetration", True, True, True),
        ("no_contact", False, False, False),
        ("no_contact", False, True, True),
    ],
)
def test_initial_floor_contact_policies(monkeypatch, policy, penetrates, touches, rejected):
    monkeypatch.setattr(evaluation, "has_floor_penetration", lambda *_args: penetrates)
    monkeypatch.setattr(evaluation, "has_floor_contact", lambda *_args: touches)
    config = WalkingEvaluationConfig(
        initial_floor_contact_policy=policy, max_creature_height=0.0
    )
    model, data = placed_walker(make_definition("walking_x"))

    failure = evaluation.start_rule_failure(model, data, config)

    assert (failure == INITIAL_FLOOR_OVERLAP_REASON) is rejected


def test_unknown_floor_contact_policy_raises_instead_of_allowing():
    # A config subclass that skips super().__post_init__() bypasses validation;
    # scoring must still refuse an unknown policy rather than treat it as "allow".
    config = WalkingEvaluationConfig()
    object.__setattr__(config, "initial_floor_contact_policy", "contacts")
    model, data = placed_walker(make_definition("walking_x"))

    with pytest.raises(ValueError, match="Unknown initial floor contact policy: 'contacts'"):
        evaluation.start_rule_failure(model, data, config)


def test_detects_nonparent_contact_but_parent_filter_remains_enabled():
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option gravity="0 0 0"/>
          <worldbody>
            <body name="root">
              <freejoint/>
              <geom name="root_geom" type="sphere" size="0.1" pos="0 0 1"/>
              <body name="first_child">
                <joint type="hinge" axis="1 0 0"/>
                <geom name="first_geom" type="sphere" size="0.2"/>
              </body>
              <body name="second_child">
                <joint type="hinge" axis="0 1 0"/>
                <geom name="second_geom" type="sphere" size="0.2"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    assert data.ncon == 1
    assert has_nonparent_self_collision(model, data)


def test_disallowed_collision_assigns_low_fitness(monkeypatch):
    from evc3d import evaluation

    genotype = load_genotype_from_json(GENOTYPE_PATH)
    monkeypatch.setattr(
        evaluation, "has_nonparent_self_collision", lambda _model, _data: True
    )
    result = evaluate_task(
        genotype,
        SWIMMING_X_TASK,
        SwimmingEvaluationConfig(
            episode_seconds=0.02,
            disallow_collision=True,
        ),
    )

    assert result.fitness == -1_000.0
    assert result.disqualified
    assert not result.build_failed
    assert "self-collision" in result.failure_reason


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("qvel", 1_001.0),
        ("qacc", 100_001.0),
    ],
)
def test_excessive_velocity_or_acceleration_is_rejected(field_name, value):
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <body>
              <freejoint/>
              <geom type="sphere" size="0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    data.time = 0.01
    getattr(data, field_name)[0] = value

    failure = simulation_failure_reason(
        data,
        previous_time=0.0,
        config=SwimmingEvaluationConfig(),
    )

    assert failure == NUMERICAL_INSTABILITY_REASON


def test_simulation_time_reset_is_rejected():
    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <body>
              <freejoint/>
              <geom type="sphere" size="0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    data.time = 0.01

    failure = simulation_failure_reason(
        data,
        previous_time=0.06,
        config=SwimmingEvaluationConfig(),
    )

    assert failure == NUMERICAL_INSTABILITY_REASON


def test_evaluation_rejects_numerical_instability(monkeypatch):
    from evc3d import evaluation

    genotype = load_genotype_from_json(GENOTYPE_PATH)
    original_step = evaluation.mujoco.mj_step

    def inject_excessive_acceleration(model, data):
        original_step(model, data)
        data.qacc[0] = 100_001.0

    monkeypatch.setattr(
        evaluation.mujoco,
        "mj_step",
        inject_excessive_acceleration,
    )
    result = evaluate_task(
        genotype,
        SWIMMING_X_TASK,
        SwimmingEvaluationConfig(episode_seconds=0.02),
    )

    assert result.fitness == -1_000.0
    assert result.build_failed
    assert result.failure_reason == NUMERICAL_INSTABILITY_REASON


@pytest.mark.parametrize(
    ("geom_xml", "expected_volume"),
    [
        ('<geom type="box" size="1 2 3"/>', 48.0),
        ('<geom type="ellipsoid" size="1 2 3"/>', 8.0 * math.pi),
        (
            '<geom type="capsule" size="0.5" fromto="-2 0 0 2 0 0"/>',
            7.0 / 6.0 * math.pi,
        ),
        (
            '<geom type="cylinder" size="0.5" fromto="-2 0 0 2 0 0"/>',
            math.pi,
        ),
    ],
)
def test_creature_volume_sums_generated_body_volumes_only(
    geom_xml,
    expected_volume,
):
    model = mujoco.MjModel.from_xml_string(
        f"""
        <mujoco>
          <worldbody>
            <geom type="plane" size="5 5 0.1"/>
            <body>
              <freejoint/>
              {geom_xml}
            </body>
          </worldbody>
        </mujoco>
        """
    )

    assert _creature_volume(model) == pytest.approx(expected_volume)


def test_volume_penalty_has_cutoff_then_grows_linearly():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    baseline = evaluate_task(
        genotype,
        SWIMMING_X_TASK,
        SwimmingEvaluationConfig(episode_seconds=0.02, volume_weight=0.0),
    )
    below_cutoff = evaluate_task(
        genotype,
        SWIMMING_X_TASK,
        SwimmingEvaluationConfig(
            episode_seconds=0.02,
            volume_weight=1.0,
            volume_penalty_cutoff=0.1,
        ),
    )
    above_cutoff = evaluate_task(
        genotype,
        SWIMMING_X_TASK,
        SwimmingEvaluationConfig(
            episode_seconds=0.02,
            volume_weight=1.0,
            volume_penalty_cutoff=0.05,
        ),
    )

    assert baseline.total_volume < 0.1
    assert below_cutoff.fitness == pytest.approx(baseline.fitness)
    assert baseline.fitness - above_cutoff.fitness == pytest.approx(
        baseline.total_volume - 0.05
    )


def test_creature_above_maximum_volume_is_rejected_before_simulation():
    genotype = build_genotype(
        root="body",
        spec={
            "body": {
                "size": (0.6, 0.6, 0.6),
                "joint_type": "free",
            }
        },
    )

    result = evaluate_task(
        genotype,
        SWIMMING_X_TASK,
        SwimmingEvaluationConfig(episode_seconds=0.02, max_volume=1.0),
    )

    assert result.fitness == -1_000.0
    assert result.build_failed
    assert "exceeds maximum allowed volume" in result.failure_reason


def test_body_below_minimum_volume_is_rejected_before_flying_bonus():
    genotype = build_genotype(
        root="body",
        spec={
            "body": {
                "size": (0.01, 0.01, 0.001),
                "joint_type": "free",
            }
        },
    )

    result = evaluate_task(
        genotype,
        FLYING_X_TASK,
        FlyingEvaluationConfig(episode_seconds=0.02, min_body_volume=1e-6),
    )

    assert result.fitness == -1_000.0
    assert result.build_failed
    assert "below the minimum allowed volume" in result.failure_reason
    assert result.no_ground_touch_bonus == 0.0


def test_flying_total_volume_below_minimum_is_rejected_before_simulation():
    genotype = build_genotype(
        root="body",
        spec={
            "body": {
                "size": (0.02, 0.02, 0.02),
                "joint_type": "free",
            }
        },
    )

    result = evaluate_task(
        genotype,
        FLYING_X_TASK,
        FlyingEvaluationConfig(episode_seconds=0.02),
    )

    assert result.fitness == -1_000.0
    assert result.build_failed
    assert "total volume is below the minimum allowed volume" in result.failure_reason
    assert result.no_ground_touch_bonus == 0.0


def test_control_energy_scales_with_squared_motor_gear():
    low_gear = evaluate_task(
        _single_motor_genotype(10.0),
        SWIMMING_X_TASK,
        SwimmingEvaluationConfig(episode_seconds=0.01),
    )
    high_gear = evaluate_task(
        _single_motor_genotype(20.0),
        SWIMMING_X_TASK,
        SwimmingEvaluationConfig(episode_seconds=0.01),
    )

    assert low_gear.control_energy > 0.0
    assert high_gear.control_energy == pytest.approx(4.0 * low_gear.control_energy)


def test_zero_neural_weights_produce_zero_control():
    model, data, builder = _neural_single_motor_model((0.0,))

    apply_controller(model, data, builder.actuator_controllers)

    assert data.ctrl[0] == pytest.approx(0.0)


def test_neural_output_sign_maps_to_control_direction():
    positive_model, positive_data, positive_builder = _neural_single_motor_model((1.0,))
    negative_model, negative_data, negative_builder = _neural_single_motor_model((-1.0,))

    apply_controller(positive_model, positive_data, positive_builder.actuator_controllers)
    apply_controller(negative_model, negative_data, negative_builder.actuator_controllers)

    assert positive_data.ctrl[0] > 0.0
    assert negative_data.ctrl[0] < 0.0
    assert positive_data.ctrl[0] == pytest.approx(-negative_data.ctrl[0])


@pytest.mark.parametrize("old_name", ["distance_weight", "speed_weight"])
@pytest.mark.parametrize(
    "config_type",
    [
        SwimmingAwayEvaluationConfig,
        WalkingAwayEvaluationConfig,
        FlyingAwayEvaluationConfig,
        FlyingEvaluationConfig,
    ],
)
def test_configs_reject_retired_speed_weight_names(config_type, old_name):
    with pytest.raises(TypeError):
        config_type(**{old_name: 1.0})


def test_speed_weights_are_named_after_the_speed_they_weight():
    for config_type in (
        SwimmingAwayEvaluationConfig,
        WalkingAwayEvaluationConfig,
        FlyingAwayEvaluationConfig,
    ):
        assert hasattr(config_type(), "origin_speed_weight")
    for config_type in (
        SwimmingEvaluationConfig,
        WalkingEvaluationConfig,
        FlyingEvaluationConfig,
    ):
        assert hasattr(config_type(), "forward_speed_weight")


def test_swimming_away_fitness_maximizes_average_origin_speed():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    result = evaluate_task(
        genotype,
        SWIMMING_AWAY_TASK,
        SwimmingAwayEvaluationConfig(
            episode_seconds=0.02,
            energy_weight=0.0,
            angular_speed_weight=0.0,
            body_count_weight=0.0,
            volume_weight=0.0,
        ),
    )

    assert result.fitness == pytest.approx(result.average_origin_speed)
    assert result.origin_distance >= abs(result.forward_distance)


def test_flying_fitness_uses_xy_speed_and_penalizes_ground_contact():
    config = FlyingAwayEvaluationConfig(
        origin_speed_weight=0.1,
        energy_weight=0.0,
        height_loss_weight=1.0,
        angular_speed_weight=0.0,
        body_count_weight=0.0,
        volume_weight=0.0,
        ground_touch_weight=0.5,
        episode_seconds=10.0,
    )
    # First contact halfway through the episode: penalty 0.5 * (1 - 0.5).
    metrics = {
        "origin_distance": 20.0,
        "forward_distance": 12.0,
        "average_origin_speed": 4.0,
        "average_forward_speed": 2.0,
        "height_loss": 0.5,
        "first_ground_contact_time": 5.0,
        "control_energy": 0.0,
        "mean_angular_speed": 0.0,
        "body_count": 1,
        "total_volume": 0.0,
    }

    assert flying_away_episode_fitness(config, metrics) == pytest.approx(
        0.4 - 0.5 - 0.25
    )

    metrics["height_loss"] = 0.0
    metrics["first_ground_contact_time"] = None
    assert flying_away_episode_fitness(config, metrics) == pytest.approx(
        0.4 + config.no_ground_touch_bonus
    )


def test_x_axis_flying_fitness_uses_forward_speed():
    metrics = {
        "origin_distance": 4.0,
        "average_origin_speed": 4.0,
        "forward_distance": 2.0,
        "average_forward_speed": 2.0,
        "sideways_drift_speed": 0.0,
        "height_loss": 0.0,
        "first_ground_contact_time": None,
        "control_energy": 0.0,
        "mean_angular_speed": 0.0,
        "simulated_seconds": 1.0,
        "actuator_count": 0,
        "body_count": 0,
        "total_volume": 0.0,
    }

    config = FlyingEvaluationConfig(
        forward_speed_weight=1.0, energy_weight=0.0, height_loss_weight=0.0,
        angular_speed_weight=0.0, body_count_weight=0.0, volume_weight=0.0,
        no_ground_touch_bonus=0.0,
    )
    assert flying_x_episode_fitness(config, metrics) == pytest.approx(2.0)


def test_flying_passive_baseline_blends_controlled_gain(monkeypatch):
    from evc3d import evaluation

    controlled_metrics = {
        "origin_distance": 2.0,
        "average_origin_speed": 2.0,
        "forward_distance": 2.0,
        "average_forward_speed": 2.0,
        "sideways_drift_speed": 0.0,
        "height_loss": 0.0,
        "first_ground_contact_time": None,
        "control_energy": 0.0,
        "mean_angular_speed": 0.0,
        "simulated_seconds": 1.0,
        "actuator_count": 0,
        "body_count": 0,
        "total_volume": 0.0,
    }
    passive_metrics = dict(controlled_metrics, average_forward_speed=0.5)

    def fake_run(
        _model, _data, _builder, _config, _policy, apply_controls=True, **_kwargs
    ):
        return controlled_metrics.copy() if apply_controls else passive_metrics.copy()

    config = FlyingEvaluationConfig(
        forward_speed_weight=1.0,
        energy_weight=0.0,
        height_loss_weight=0.0,
        angular_speed_weight=0.0,
        body_count_weight=0.0,
        volume_weight=0.0,
        fitness_gain_fraction=0.5,
        no_ground_touch_bonus=0.0,
    )
    monkeypatch.setattr(evaluation, "copy_simulation_state", lambda *_args: object())
    monkeypatch.setattr(evaluation, "_run_episode", fake_run)

    monkeypatch.setattr(evaluation, "_build_model", lambda *_args: (object(), object(), SimpleNamespace(root_body_name="body_1")))
    monkeypatch.setattr(evaluation, "start_episode", lambda *_args, **_kwargs: None)
    result = evaluate_task(object(), FLYING_X_TASK, config)

    assert result.controlled_fitness == pytest.approx(2.0)
    assert result.passive_fitness == pytest.approx(0.5)
    assert result.fitness_gain == pytest.approx(1.5)
    assert result.fitness == pytest.approx(1.75)


def test_walking_away_fitness_maximizes_average_origin_speed():
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    result = evaluate_task(
        genotype,
        WALKING_AWAY_TASK,
        WalkingAwayEvaluationConfig(
            episode_seconds=0.02,
            settle_seconds=0.02,
            energy_weight=0.0,
            angular_speed_weight=0.0,
            body_count_weight=0.0,
            volume_weight=0.0,
            height_loss_weight=0.0,
        ),
    )

    assert result.fitness == pytest.approx(result.average_origin_speed)
    assert result.origin_distance >= abs(result.forward_distance)


def test_jump_height_counts_only_airborne_rise_since_each_takeoff(monkeypatch):
    model, data = placed_walker(make_definition("walking_jump"))
    grounded = False
    monkeypatch.setattr(evaluation, "has_floor_contact", lambda *_: grounded)
    tracker = evaluation._JumpHeightTracker(model, data)
    for grounded, height in (
        (False, 2.0),  # No takeoff yet.
        (True, 0.2),
        (True, 0.8),   # Straightening the legs on the ground.
        (False, 1.1),
        (True, 0.2),
        (False, 0.7),  # Higher jump despite a lower absolute peak.
        (False, 0.4),
        (True, 0.2),
    ):
        data.subtree_com[0, 2] = height
        tracker.update(model, data)
    assert tracker.jump_height == pytest.approx(0.5)


def test_walking_jump_fitness_is_peak_height_and_requires_liftoff():
    definition = make_definition("walking_jump", episode_seconds=1.0)
    assert definition.environment == replace(
        WALKING_X_ENVIRONMENT, name="walking_jump", max_motor_effort=20.0, physics_substeps=4
    )
    genotype = load_genotype_from_json("examples/jumper_sine.json")
    result = evaluate_task(genotype, definition)
    assert not result.build_failed and not result.disqualified
    assert result.fitness == result.jump_height > 0.01

    genotype.connections["push"].control_amp = 0.0
    stationary = evaluate_task(genotype, definition)
    assert stationary.fitness == stationary.jump_height == 0.0


def test_jump_rejects_airborne_start_at_settling_timeout():
    definition = make_definition(
        "walking_jump", settle_seconds=0.0, rest_seconds=0.01, max_settle_seconds=0.05
    )
    result = evaluate_task(load_genotype_from_json("examples/jumper_sine.json"), definition)
    assert result.build_failed
    assert "did not come to rest" in result.failure_reason
    assert result.fitness == definition.config.build_failure_fitness
    assert result.simulated_seconds == 0.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"rest_seconds": 0.0},
        {"rest_speed": -1.0},
        {"joint_rest_speed": 0.0},
        {"max_settle_seconds": 0.9},
        {"max_settle_seconds": 1.0, "rest_seconds": 1.5},
    ],
)
def test_jump_rejects_invalid_settling_settings(overrides):
    with pytest.raises(ValueError, match=next(iter(overrides))):
        WalkingJumpEvaluationConfig(**overrides)


def test_start_rules_are_enforced_for_scoring_and_skipped_for_viewing():
    definition = make_definition("walking_x", max_creature_height=0.01)

    model, data = placed_walker(definition)
    failure = start_episode(
        model, data, definition.config, definition.environment,
        start_check=start_rule_failure,
    )
    assert failure.startswith(evaluation.MAXIMUM_CREATURE_HEIGHT_REASON)

    model, data = placed_walker(definition)
    assert start_episode(
        model, data, definition.config, definition.environment
    ) is None


INVALID_CONFIG_VALUES = [
    ({"episode_seconds": 0.0}, "episode_seconds must be greater than zero"),
    ({"episode_seconds": -1.0}, "episode_seconds must be greater than zero"),
    ({"max_body_count": 0}, "max_body_count must be at least 1"),
    ({"body_count_weight": -0.1}, "body_count_weight must be non-negative"),
    ({"volume_weight": -0.1}, "volume_weight must be non-negative"),
    ({"min_body_volume": -1e-6}, "min_body_volume must be non-negative"),
    ({"min_total_volume": -0.1}, "min_total_volume must be non-negative"),
    ({"max_volume": 0.1, "volume_penalty_cutoff": 0.5}, "max_volume must be greater than volume_penalty_cutoff"),
    ({"settle_seconds": -1.0}, "settle_seconds must be non-negative"),
    ({"initial_floor_contact_policy": "sometimes"}, "initial_floor_contact_policy must be one of"),
    ({"target_direction": (0.0, 0.0, 0.0)}, "target_direction must have three finite components"),
    ({"target_direction": (1.0, 0.0)}, "target_direction must have three finite components"),
    ({"target_direction": (1.0, math.nan, 0.0)}, "target_direction must have three finite components"),
    ({"episode_seconds": math.inf}, "episode_seconds must be finite"),
    ({"settle_seconds": math.inf}, "settle_seconds must be finite"),
    ({"volume_weight": math.inf}, "volume_weight must be finite"),
    ({"max_volume": -math.inf}, "max_volume must be finite"),
    ({"max_abs_velocity": 0.0}, "max_abs_velocity must be greater than zero"),
]
ALL_TASK_CONFIGS = [
    SwimmingEvaluationConfig,
    SwimmingAwayEvaluationConfig,
    WalkingEvaluationConfig,
    WalkingAwayEvaluationConfig,
    WalkingJumpEvaluationConfig,
    FlyingEvaluationConfig,
    FlyingAwayEvaluationConfig,
]


@pytest.mark.parametrize("config_type", ALL_TASK_CONFIGS)
@pytest.mark.parametrize(("values", "message"), INVALID_CONFIG_VALUES)
def test_task_configs_reject_invalid_values_when_built_in_code(config_type, values, message):
    with pytest.raises(ValueError, match=message):
        config_type(**values)


def _float_field_names(config_type):
    config = config_type()
    return [
        item.name
        for item in dataclasses.fields(config)
        if isinstance(getattr(config, item.name), float)
    ]


@pytest.mark.parametrize("config_type", ALL_TASK_CONFIGS)
def test_task_configs_reject_nan_in_every_float_field(config_type):
    names = _float_field_names(config_type)
    assert "volume_weight" in names and "max_volume" in names
    for name in names:
        with pytest.raises(ValueError, match=f"{name} must be a number, not NaN"):
            config_type(**{name: math.nan})


@pytest.mark.parametrize("config_type", ALL_TASK_CONFIGS)
@pytest.mark.parametrize("name", sorted(UNBOUNDED_LIMIT_FIELDS))
def test_task_configs_accept_infinite_upper_limits(config_type, name):
    assert getattr(config_type(**{name: math.inf}), name) == math.inf


@pytest.mark.parametrize("config_type", [FlyingEvaluationConfig, FlyingAwayEvaluationConfig])
@pytest.mark.parametrize("fraction", [-0.1, 1.5])
def test_flying_configs_reject_fitness_gain_fraction_outside_unit_interval(config_type, fraction):
    with pytest.raises(ValueError, match="fitness_gain_fraction must be between 0 and 1"):
        config_type(fitness_gain_fraction=fraction)


@pytest.mark.parametrize("config_type", ALL_TASK_CONFIGS)
def test_task_config_defaults_are_valid(config_type):
    config_type()


@pytest.mark.parametrize("task", task_names())
def test_generic_failed_result_zero_fills_every_metric(task):
    from dataclasses import fields

    definition = task_definition(task)
    result = definition.failed_task_callback(definition.config, "boom")

    assert isinstance(result, definition.result_type)
    assert result.fitness == definition.config.build_failure_fitness
    assert result.build_failed and not result.disqualified
    assert result.failure_reason == "boom"
    for item in fields(result):
        if item.name in ("fitness", "build_failed", "disqualified", "failure_reason"):
            continue
        assert getattr(result, item.name) in (0, 0.0, None), item.name


def test_generic_failed_result_flags_collision_as_disqualified():
    from evc3d.evolution_tasks.shared import DISALLOWED_COLLISION_REASON

    definition = task_definition("walking_x")
    result = definition.failed_task_callback(
        definition.config, DISALLOWED_COLLISION_REASON
    )

    assert result.disqualified and not result.build_failed


def test_make_result_keeps_declared_metrics_and_requires_them():
    from evc3d.evolution_tasks.shared import make_result

    definition = task_definition("swimming_x")
    metrics = {
        name: 1.0
        for name in (
            "origin_distance", "average_origin_speed", "forward_distance",
            "average_forward_speed", "sideways_drift_speed", "control_energy",
            "mean_angular_speed", "simulated_seconds", "vertical_drift_speed",
        )
    }
    metrics.update(actuator_count=1, body_count=1, total_volume=1.0, height_loss=9.0)

    result = make_result(definition.result_type, 2.0, metrics)
    assert result.fitness == 2.0
    assert not hasattr(result, "height_loss")  # undeclared metrics are ignored

    del metrics["vertical_drift_speed"]
    with pytest.raises(TypeError):
        make_result(definition.result_type, 2.0, metrics)


def test_ground_touch_terms():
    from evc3d.evolution_tasks.families import ground_touch_terms

    config = FlyingEvaluationConfig(
        episode_seconds=10.0, ground_touch_weight=0.5, no_ground_touch_bonus=7.0
    )
    assert ground_touch_terms(config, None) == (0.0, 7.0)
    assert ground_touch_terms(config, 5.0) == pytest.approx((0.25, 0.0))
    assert ground_touch_terms(config, 10.0) == pytest.approx((0.0, 0.0))
    assert ground_touch_terms(config, 0.0) == pytest.approx((0.5, 0.0))


def test_helper_modules_are_not_loaded_as_tasks():
    from evc3d.evolution_tasks import NON_TASK_MODULES

    assert {"shared", "config", "families"} <= NON_TASK_MODULES
    assert not NON_TASK_MODULES & set(task_names())
    for helper in NON_TASK_MODULES:
        with pytest.raises((KeyError, ValueError, TypeError)):
            load_task_definition(helper)


def test_rollout_reports_every_measurable_metric_for_a_plain_task():
    genotype = build_genotype(
        root="body",
        spec={"body": {"size": (0.1, 0.1, 0.1), "joint_type": "free"}},
    )
    config = SwimmingEvaluationConfig(episode_seconds=0.05)
    definition = make_definition("swimming_x")
    builder = PhenotypeBuilder(genotype, definition)
    model = mujoco.MjModel.from_xml_string(builder.build())
    data = mujoco.MjData(model)

    metrics = _run_episode(model, data, builder, config)

    assert not isinstance(metrics, str)
    assert {"vertical_drift_speed", "height_loss", "first_ground_contact_time"} <= set(metrics)
    assert metrics["first_ground_contact_time"] is None
    assert "mean_upright_error" not in metrics  # needs a root body name


def test_physics_substeps_keep_control_rate_and_divide_the_timestep(monkeypatch):
    from evc3d import evaluation as evaluation_module

    definition = task_definition("swimming_away")
    genotype = load_genotype_from_json(GENOTYPE_PATH)
    config = SwimmingAwayEvaluationConfig(episode_seconds=0.1)
    calls = []
    real_apply = evaluation_module.apply_controller

    def counting_apply(model, data, controllers, brain=None):
        calls.append(round(float(data.time), 9))
        real_apply(model, data, controllers, brain)

    monkeypatch.setattr(evaluation_module, "apply_controller", counting_apply)
    fine_environment = dataclasses.replace(
        definition.environment, physics_substeps=4, integrator="RK4"
    )
    result = evaluate_task(genotype, definition, config, fine_environment)

    assert not result.build_failed
    assert len(calls) == 10  # once per 0.01 s control step, not per 0.0025 s substep
    assert calls[:3] == pytest.approx([0.0, 0.01, 0.02])
    model = mujoco.MjModel.from_xml_string(
        PhenotypeBuilder(genotype, dataclasses.replace(definition, environment=fine_environment)).build()
    )
    assert model.opt.timestep == pytest.approx(0.0025)
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4


def test_default_environment_keeps_euler_and_original_timestep():
    definition = task_definition("swimming_away")
    xml_root = ET.fromstring(
        PhenotypeBuilder(load_genotype_from_json(GENOTYPE_PATH), definition).build()
    )
    option = xml_root.find("option")
    assert option.get("timestep") == "0.01"
    assert option.get("integrator") is None


@pytest.mark.parametrize(
    "overrides", [{"integrator": "Verlet"}, {"physics_substeps": 0}]
)
def test_environment_rejects_bad_integration_settings(overrides):
    from evc3d.evolution_tasks.config import EnvironmentFamily

    with pytest.raises(ValueError):
        EnvironmentFamily(**overrides)


# --- swimming_target ---------------------------------------------------------


def test_target_offsets_are_seeded_opposite_pairs_within_range():
    from evc3d.evolution_tasks.swimming_target import target_offsets

    offsets = target_offsets(seed=7, episodes=6, distance_range=(0.5, 1.5))
    assert len(offsets) == 6
    for plus, minus in zip(offsets[::2], offsets[1::2]):
        np.testing.assert_allclose(plus, -minus)
        assert 0.5 <= np.linalg.norm(plus) <= 1.5
    np.testing.assert_allclose(offsets, target_offsets(7, 6, (0.5, 1.5)))
    assert not np.allclose(offsets[0], target_offsets(8, 6, (0.5, 1.5))[0])
    # Directions cover 3D, not just a plane.
    assert any(abs(offset[2]) > 0.05 for offset in offsets)


@pytest.mark.parametrize(
    "overrides, message",
    (
        ({"target_episodes": 3}, "even integer"),
        ({"target_episodes": 0}, "even integer"),
        ({"target_distance_range": (0.05, 1.0)}, "reach_radius < MIN"),
        ({"target_distance_range": (1.0, 0.5)}, "reach_radius < MIN"),
        ({"target_index": 6}, "target_index"),
        ({"reach_radius": -0.1}, "reach_radius"),
    ),
)
def test_target_config_rejects_invalid_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        SwimmingTargetEvaluationConfig(**overrides)


def test_target_config_stores_the_distance_range_as_a_tuple():
    config = SwimmingTargetEvaluationConfig(target_distance_range=[0.4, 1.2])
    assert config.target_distance_range == (0.4, 1.2)


@pytest.mark.parametrize(
    "path",
    (
        "examples/example_genotype_neural.json",
        "examples/example_genotype_graph.json",
        "examples/swimmer_eye_graph.json",
    ),
)
def test_creatures_that_ignore_their_eyes_cannot_close_on_targets(path):
    # Opposite target pairs: |p - t| + |p + t| >= 2|t| for any path p, so a
    # creature whose motion does not depend on the light closes <= 0 on average.
    result = evaluate_task(
        load_genotype_from_json(path), task_definition("swimming_target")
    )
    assert not result.build_failed and not result.disqualified
    assert result.mean_target_closure <= 1e-9
    assert result.fitness < 0.0


def test_target_task_scores_every_target_and_averages_the_metrics():
    from evc3d.evolution_tasks.swimming_target import target_offsets

    genotype = load_genotype_from_json("examples/swimmer_eye_graph.json")
    definition = task_definition("swimming_target")
    config = replace(definition.config, target_seed=11, target_episodes=4)
    result = evaluate_task(genotype, definition, config=config)
    offsets = target_offsets(11, 4, config.target_distance_range)
    distances = [np.linalg.norm(offset) for offset in offsets]
    assert result.initial_target_distance == pytest.approx(np.mean(distances))

    model, _, builder = evaluation._build_model(genotype, definition)
    per_target = [
        evaluation._score_episode(
            model,
            mujoco.MjData(model),
            builder,
            definition,
            replace(config, target_index=index),
        )
        for index in range(4)
    ]
    assert result.fitness == pytest.approx(np.mean([r.fitness for r in per_target]))
    assert result.body_count == per_target[0].body_count


def test_target_tracker_measures_closure_and_time_at_the_target():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><site name="light_source" pos="1 0 0"/>'
        '<body><freejoint/><geom size="0.1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tracker = evaluation._TargetTracker(model, data, np.zeros(3), reach_radius=0.1)
    for x in (0.5, 0.95, 1.0):
        tracker.update(data, np.array((x, 0.0, 0.0)))
    metrics = tracker.metrics()
    assert metrics["initial_target_distance"] == pytest.approx(1.0)
    assert metrics["final_target_distance"] == pytest.approx(0.0)
    assert metrics["min_target_distance"] == pytest.approx(0.0)
    # Closed 0.5, then 0.9 twice: within reach counts as at the target.
    assert metrics["mean_target_closure"] == pytest.approx((0.5 + 0.9 + 0.9) / 3)
    assert metrics["time_within_reach_fraction"] == pytest.approx(2 / 3)
    assert metrics["target_reached_fraction"] == 1.0


def test_one_eyed_genotype_runs_on_both_swimming_tasks():
    genotype = load_genotype_from_json("examples/swimmer_eye_neural.json")
    for task in ("swimming_target", "swimming_away"):
        result = evaluate_task(genotype, task_definition(task))
        assert not result.build_failed and not result.disqualified


def test_target_task_penalizes_creatures_that_stay_put():
    from evc3d.evolution_tasks.swimming_target import fitness_callback, stillness_penalty

    config = SwimmingTargetEvaluationConfig()
    assert config.stall_min_speed > 0.0
    assert stillness_penalty(config, 1.0) == pytest.approx(config.still_weight)
    assert stillness_penalty(config, 0.25) == pytest.approx(config.still_weight / 4)
    assert stillness_penalty(config, 0.0) == 0.0
    assert stillness_penalty(replace(config, still_weight=0.0), 1.0) == 0.0

    metrics = {
        name: 0.0 for name in (
            "origin_distance", "average_origin_speed", "forward_distance",
            "average_forward_speed", "sideways_drift_speed", "control_energy",
            "mean_angular_speed", "simulated_seconds", "total_volume",
            "vertical_drift_speed", "initial_target_distance", "final_target_distance",
            "min_target_distance", "mean_target_closure", "time_within_reach_fraction",
            "target_reached_fraction",
        )
    }
    metrics.update(actuator_count=0, body_count=1, stall_fraction=1.0)
    still = fitness_callback(config, metrics, None)
    assert still.fitness == pytest.approx(-config.still_weight)
    assert still.stillness_penalty == pytest.approx(config.still_weight)
    assert still.stall_fraction == 1.0
    moved = fitness_callback(config, dict(metrics, stall_fraction=0.0), None)
    assert moved.fitness == pytest.approx(0.0) and moved.stillness_penalty == 0.0


def _stall_fraction(path, horizontal=False, min_speed=0.01, grace=2.0, window=1.0):
    """Run a _TargetTracker (target 1 m along x) along ``path(t)`` for 10 s."""
    from evc3d.evaluation import _TargetTracker

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><site name="light_source" pos="1 0 0"/>'
        "</worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tracker = _TargetTracker(
        model, data, np.asarray(path(0.0)), 0.1, horizontal=horizontal,
        stall_min_speed=min_speed, stall_grace_seconds=grace,
        stall_window_seconds=window,
    )
    for step in range(1, 1001):
        data.time = step * 0.01
        tracker.update(data, np.asarray(path(data.time)))
    return tracker.metrics()["stall_fraction"]


def test_stall_fraction_counts_stopping_short_of_the_target():
    # Standing still from the start: every counted step is a full stall.
    assert _stall_fraction(lambda t: (0.0, 0.0, 0.0)) == pytest.approx(1.0)
    # Moving steadily (here away from the target) at twice the threshold: none.
    assert _stall_fraction(lambda t: (0.0, 0.02 * t, 0.0)) == 0.0
    # Graded: half the threshold speed counts half.
    assert _stall_fraction(lambda t: (0.0, 0.005 * t, 0.0)) == pytest.approx(0.5)
    # A dash in the first second, then a stop short of the target: stalled
    # from the end of the grace period on.
    dash = lambda t: (0.5 * min(t, 1.0), 0.0, 0.0)
    assert _stall_fraction(dash) == pytest.approx(1.0)
    # Reaching the target, then resting there, is not stalling.
    arrive = lambda t: (min(t, 0.95), 0.0, 0.0)
    assert _stall_fraction(arrive) == 0.0
    # Slow at first is free during the grace period: a creature that starts
    # moving at 1 s is not penalized at all with a 2 s grace...
    late = lambda t: (0.0, 0.05 * max(t - 1.0, 0.0), 0.0)
    assert _stall_fraction(late) == 0.0
    # ...but is without one (counting starts once a full window has passed).
    assert _stall_fraction(late, grace=0.0) > 0.0
    # Walkers: moving only up and down is standing still along the floor.
    bob = lambda t: (0.0, 0.0, 0.05 * t)
    assert _stall_fraction(bob) == 0.0
    assert _stall_fraction(bob, horizontal=True) == pytest.approx(1.0)
    # stall_min_speed 0 turns it off.
    assert _stall_fraction(lambda t: (0.0, 0.0, 0.0), min_speed=0.0) == 0.0


def test_stall_settings_are_validated():
    with pytest.raises(ValueError, match="stall_min_speed"):
        SwimmingTargetEvaluationConfig(stall_min_speed=-1.0)
    with pytest.raises(ValueError, match="stall_window_seconds"):
        WalkingTargetEvaluationConfig(stall_window_seconds=0.0)


def test_target_task_rejects_negative_stillness_settings():
    with pytest.raises(ValueError, match="still_weight"):
        SwimmingTargetEvaluationConfig(still_weight=-1.0)


def test_pair_separation_measures_how_differently_a_creature_answers_opposite_targets():
    definition = task_definition("swimming_target")
    blind = load_genotype_from_json("examples/example_genotype_graph.json")
    result = evaluate_task(blind, definition)
    # The same movement for both targets of a pair: no separation.
    assert result.pair_separation == pytest.approx(0.0, abs=1e-9)
    weighted = replace(definition.config, light_response_weight=0.25)
    assert evaluate_task(blind, definition, config=weighted).fitness == pytest.approx(result.fitness)


def test_light_response_term_rewards_separation_and_is_off_by_default():
    from evc3d.evolution_tasks.swimming_target import fitness_callback

    metrics = {
        name: 0.0 for name in (
            "origin_distance", "average_origin_speed", "forward_distance",
            "average_forward_speed", "sideways_drift_speed", "control_energy",
            "mean_angular_speed", "simulated_seconds", "total_volume",
            "vertical_drift_speed", "initial_target_distance", "final_target_distance",
            "min_target_distance", "mean_target_closure", "time_within_reach_fraction",
            "target_reached_fraction",
        )
    }
    metrics.update(
        actuator_count=0, body_count=1, origin_distance=1.0, pair_separation=1.0,
        stall_fraction=0.0,
    )
    config = SwimmingTargetEvaluationConfig()
    assert config.light_response_weight == 0.10  # on by default
    off = replace(config, light_response_weight=0.0)
    assert fitness_callback(off, metrics, None).fitness == pytest.approx(0.0)
    weighted = replace(config, light_response_weight=0.25)
    expected = 0.25 * 1.0 / config.target_distance_range[1]
    assert fitness_callback(weighted, metrics, None).fitness == pytest.approx(expected)
    with pytest.raises(ValueError, match="light_response_weight"):
        SwimmingTargetEvaluationConfig(light_response_weight=-1.0)



# --- walking_target ----------------------------------------------------------


def test_planar_target_offsets_are_horizontal_opposite_pairs():
    from evc3d.evolution_tasks.targets import target_offsets

    offsets = target_offsets(seed=3, episodes=8, distance_range=(0.5, 1.5), planar=True)
    for plus, minus in zip(offsets[::2], offsets[1::2]):
        np.testing.assert_allclose(plus, -minus)
        assert plus[2] == 0.0
        assert 0.5 <= np.linalg.norm(plus) <= 1.5
    np.testing.assert_allclose(offsets, target_offsets(3, 8, (0.5, 1.5), planar=True))


def test_walking_targets_are_placed_on_a_ring_once_the_creature_has_settled():
    from evc3d.evolution_tasks.targets import target_offsets
    from evc3d.simulation import start_episode

    definition = task_definition("walking_target")
    genotype = load_genotype_from_json("examples/walker_eye_graph.json")
    model, data, _ = evaluation._build_model(genotype, definition)
    config = replace(definition.config, target_index=3)
    assert start_episode(model, data, config, definition.environment) is None
    assert data.time == 0.0
    center = evaluation._creature_center_of_mass(model, data)
    expected = target_offsets(0, 6, config.target_distance_range, planar=True)[3]
    np.testing.assert_allclose(data.site_xpos[0] - center, expected, atol=1e-9)


@pytest.mark.parametrize(
    "path", ("examples/example_genotype.json", "examples/walker_eye_graph.json")
)
def test_walkers_that_ignore_their_eyes_cannot_close_on_targets(path):
    result = evaluate_task(load_genotype_from_json(path), task_definition("walking_target"))
    assert not result.build_failed and not result.disqualified
    assert result.mean_target_closure <= 1e-9
    assert result.pair_separation == pytest.approx(0.0, abs=1e-9)


def test_target_tracker_can_ignore_height():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><site name="light_source" pos="1 0 5"/>'
        '<body><freejoint/><geom size="0.1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    flat = evaluation._TargetTracker(model, data, np.zeros(3), 0.1, horizontal=True)
    full = evaluation._TargetTracker(model, data, np.zeros(3), 0.1)
    assert flat.initial_distance == pytest.approx(1.0)
    assert full.initial_distance == pytest.approx(math.sqrt(26.0))


def test_one_eyed_genotype_runs_on_both_walking_tasks():
    genotype = load_genotype_from_json("examples/swimmer_eye_neural.json")
    for task in ("walking_target", "walking_away"):
        result = evaluate_task(genotype, task_definition(task))
        assert not result.build_failed and not result.disqualified
