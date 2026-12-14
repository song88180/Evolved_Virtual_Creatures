"""Tests for evc3d.match, the contest helpers, and the walking_cube task."""

import copy
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from evc3d import match as match_module
from evc3d.evaluation import evaluate_task
from evc3d.evolution_tasks import task_definition
from evc3d.evolution_tasks.contests import relative_score
from evc3d.evolution_tasks.walking_cube import WalkingCubeEvaluationResult
from evc3d.genotype_io import load_genotype_from_json
from evc3d.match import (
    MatchBuildFailure,
    build_match,
    evaluate_match,
    wraps_cube,
)
from helpers import make_definition

NEURAL_PATH = "examples/example_genotype_neural.json"


@pytest.fixture(scope="module")
def walker():
    return load_genotype_from_json(NEURAL_PATH)


def _hit(model, first, second):
    """MuJoCo's collision filter for two geoms."""
    return bool(
        (model.geom_contype[first] & model.geom_conaffinity[second])
        or (model.geom_contype[second] & model.geom_conaffinity[first])
    )


# --- scoring ----------------------------------------------------------------


def test_relative_score_follows_sims_formula():
    assert relative_score(1.0, 1.0) == 1.0
    assert relative_score(0.0, 2.0) == 2.0
    assert relative_score(2.0, 0.0) == 0.0
    assert relative_score(0.5, 1.5) == pytest.approx(1.5)
    assert relative_score(0.0, 0.0) == 1.0


def test_relative_scores_of_a_match_always_sum_to_two():
    for own, other in ((0.3, 0.9), (1.2, 0.2), (0.7, 0.7)):
        assert relative_score(own, other) + relative_score(other, own) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "overrides",
    (
        {"cube_size": 0.0},
        {"cube_density": -1.0},
        {"start_gap": -0.1},
        {"control_distance_factor": 0.0},
        {"control_distance_factor": 1.5},
        {"idle_stop_seconds": -1.0},
        {"idle_speed": -1.0},
        {"opponents": 0},
        {"opponents": 2.5},
    ),
)
def test_contest_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        make_definition("walking_cube", **overrides)


def test_contest_task_is_declared_a_contest_and_not_evaluated_alone(walker):
    definition = task_definition("walking_cube")
    assert definition.is_contest
    with pytest.raises(ValueError, match="against each other"):
        evaluate_task(walker, definition)


def test_wraps_cube_needs_a_contact_opposite_the_center_of_mass():
    center = np.zeros(3)
    behind = np.array((-1.0, 0.0, 0.0))
    assert not wraps_cube(np.array((-0.2, 0.0, 0.0)), center, behind)
    assert wraps_cube(np.array((0.2, 0.0, 0.0)), center, behind)


# --- the scene ----------------------------------------------------------------


@pytest.mark.parametrize("self_collision", (False, True))
def test_collision_filter_lets_creatures_meet_the_cube_floor_and_each_other(
    walker, self_collision
):
    definition = make_definition("walking_cube", self_collision=self_collision)
    match = build_match((walker, walker), definition)
    model = match.model
    first, second = match.contestants
    first_parts, second_parts = first.geom_ids, second.geom_ids
    cube, floor, probe = match.cube_geom_id, match.floor_geom_id, match.probe_geom_id

    assert all(_hit(model, g, cube) for g in first_parts + second_parts)
    assert all(_hit(model, g, floor) for g in first_parts + second_parts + [cube])
    assert all(_hit(model, f, s) for f in first_parts for s in second_parts)
    assert not any(_hit(model, probe, g) for g in range(model.ngeom) if g != probe)
    own_parts = [
        _hit(model, a, b)
        for parts in (first_parts, second_parts)
        for a in parts
        for b in parts
        if a != b
    ]
    # Parts of one creature collide with each other only when the task asks.
    assert any(own_parts) is self_collision


def test_creatures_start_on_opposite_sides_facing_the_cube(walker):
    definition = make_definition("walking_cube", start_gap=0.5, cube_size=0.4)
    match = build_match((walker, walker), definition)
    assert match.start() == {}
    first, second = match.contestants
    data, model = match.data, match.model
    assert data.time == 0.0
    cube_x = data.xpos[match.cube_body_id][0]
    assert first.center_of_mass(model, data)[0] < cube_x < second.center_of_mass(model, data)[0]
    # The first creature's x axis points at the cube, the second's away from it.
    assert data.xmat[first.root_body_id].reshape(3, 3)[0, 0] > 0.9
    assert data.xmat[second.root_body_id].reshape(3, 3)[0, 0] < -0.9
    # Nothing touches the cube yet, and each starts at least start_gap away.
    for contestant in match.contestants:
        assert match.touches_cube(contestant) == (False, False)
        assert match.cube_distance(contestant) >= 0.2 + 0.5 - 1e-6


def test_creatures_start_at_rest_at_exactly_the_start_gap_after_relaxing(walker):
    # The gap is set after the creature has settled, so it cannot sprawl or
    # topple toward the cube between being placed and the start.
    definition = make_definition("walking_cube", start_gap=0.8, cube_size=0.4)
    match = build_match((walker, walker), definition)
    assert match.start() == {}
    for contestant in match.contestants:
        assert match.cube_distance(contestant) == pytest.approx(0.2 + 0.8, abs=1e-3)
        assert np.max(np.abs(match.data.qvel[contestant.dof_ids])) < 1e-6


def test_creatures_must_come_to_rest_before_the_match_starts(walker):
    # Never resting (the speed limit is unreachable) fails both creatures,
    # instead of letting them start airborne or full of stored energy.
    definition = make_definition(
        "walking_cube", rest_speed=1e-12, max_settle_seconds=1.5
    )
    match = build_match((walker, walker), definition)
    assert match.start() == {
        0: match_module.SETTLE_FAILURE_REASON,
        1: match_module.SETTLE_FAILURE_REASON,
    }
    result, _ = evaluate_match(walker, walker, definition)
    assert result.build_failed
    assert result.failure_reason == match_module.SETTLE_FAILURE_REASON


def test_started_creatures_rest_on_the_floor(walker):
    match = build_match((walker, walker), make_definition("walking_cube"))
    assert match.start() == {}
    assert all(match._at_rest(c) for c in match.contestants)


def test_creatures_thrown_far_while_relaxing_fail(walker):
    # A drift limit smaller than any real settling movement fails both.
    definition = make_definition("walking_cube", max_settle_drift=1e-6)
    match = build_match((walker, walker), definition)
    assert match.start() == {
        0: match_module.DRIFT_FAILURE_REASON,
        1: match_module.DRIFT_FAILURE_REASON,
    }


@pytest.mark.parametrize(
    "overrides",
    ({"max_settle_drift": 0.0}, {"rest_speed": 0.0}, {"settle_seconds": 2.0, "max_settle_seconds": 1.0}),
)
def test_rest_settings_are_validated(overrides):
    with pytest.raises(ValueError):
        make_definition("walking_cube", **overrides)


def test_identical_creatures_start_symmetrically(walker):
    match = build_match((walker, walker), make_definition("walking_cube"))
    assert match.start() == {}
    first, second = match.contestants
    distances = [match.cube_distance(c) for c in match.contestants]
    assert distances[0] == pytest.approx(distances[1], abs=1e-3)


def test_touching_the_cube_is_detected(walker):
    match = build_match((walker, walker), make_definition("walking_cube"))
    assert match.start() == {}
    model, data = match.model, match.data
    first = match.contestants[0]
    joint = next(j for j in range(model.njnt) if model.jnt_bodyid[j] == first.root_body_id)
    data.qpos[int(model.jnt_qposadr[joint])] = -0.1  # into the cube
    mujoco.mj_forward(model, data)
    touching, _ = match.touches_cube(first)
    assert touching
    assert match.touches_cube(match.contestants[1])[0] is False


def test_failures_are_blamed_on_the_creature_that_went_unstable(walker):
    match = build_match((walker, walker), make_definition("walking_cube"))
    assert match.start() == {}
    first, second = match.contestants
    assert match._failures(-1.0) == {}
    match.data.qpos[first.qpos_ids[0]] = np.nan
    assert set(match._failures(-1.0)) == {0}
    match.data.qpos[first.qpos_ids[0]] = 0.0
    match.data.qpos[match._cube_qpos_ids[0]] = np.nan
    assert set(match._failures(-1.0)) == {0, 1}


# --- playing a match ------------------------------------------------------------


def test_evaluate_match_returns_task_results_that_split_two_points(walker):
    definition = make_definition("walking_cube", episode_seconds=3.0)
    first, second = evaluate_match(walker, walker, definition)
    for result in (first, second):
        assert isinstance(result, WalkingCubeEvaluationResult)
        assert not result.build_failed and not result.disqualified
        assert 0.0 <= result.match_score <= 2.0
        assert result.simulated_seconds <= 3.0 + 1e-9
    assert first.match_score + second.match_score == pytest.approx(2.0)
    assert first.cube_distance == pytest.approx(second.opponent_cube_distance)


def test_evaluate_match_is_deterministic(walker):
    definition = make_definition("walking_cube", episode_seconds=2.0)
    assert evaluate_match(walker, walker, definition) == evaluate_match(
        walker, walker, definition
    )


def test_an_idle_match_ends_early(walker):
    definition = make_definition("walking_cube", episode_seconds=10.0, idle_stop_seconds=0.5)
    still = copy.deepcopy(walker)
    for connection in still.connections.values():
        connection.control_amp = 0.0
        connection.motor_gear = 0.0
    result, _ = evaluate_match(still, still, definition)
    assert result.simulated_seconds < 10.0


def test_an_unbuildable_creature_fails_and_its_opponent_is_not_scored(walker):
    definition = make_definition("walking_cube", episode_seconds=2.0)
    tiny = copy.deepcopy(walker)
    tiny.nodes[tiny.root].size = (1e-4, 1e-4, 1e-4)
    broken, opponent = evaluate_match(tiny, walker, definition)
    assert broken.build_failed
    assert broken.fitness == definition.config.build_failure_fitness
    assert opponent is None
    with pytest.raises(MatchBuildFailure):
        build_match((tiny, walker), definition)


def _metrics(distance, **overrides):
    values = dict(
        origin_distance=0.0, average_origin_speed=0.0, forward_distance=0.0,
        average_forward_speed=0.0, sideways_drift_speed=0.0, control_energy=0.0,
        mean_angular_speed=0.0, simulated_seconds=8.0, actuator_count=2,
        body_count=2, total_volume=0.05, cube_distance=distance,
        adjusted_cube_distance=distance, cube_contact=0.0, cube_control=0.0,
    )
    values.update(overrides)
    return values


def test_closer_creature_wins_by_a_margin_and_penalties_still_apply():
    definition = make_definition("walking_cube", body_count_weight=0.0)
    callback = definition.fitness_callback
    near = callback(definition.config, _metrics(0.2), _metrics(0.8))
    far = callback(definition.config, _metrics(0.8), _metrics(0.2))
    assert near.match_score == pytest.approx(1.6)
    assert far.match_score == pytest.approx(0.4)
    assert near.fitness > far.fitness
    assert near.opponent_cube_distance == 0.8
    heavy = callback(
        replace(definition.config, body_count_weight=0.1),
        _metrics(0.2),
        _metrics(0.8),
    )
    assert heavy.fitness == pytest.approx(near.fitness - 0.1 * 2)


def test_controlling_the_cube_scores_with_the_adjusted_distance():
    definition = make_definition("walking_cube", body_count_weight=0.0)
    callback = definition.fitness_callback
    touching = callback(definition.config, _metrics(0.1), _metrics(0.1))
    wrapped = callback(
        definition.config,
        _metrics(0.1, adjusted_cube_distance=0.05, cube_control=1.0),
        _metrics(0.1),
    )
    assert touching.match_score == pytest.approx(1.0)
    assert wrapped.match_score > 1.0
