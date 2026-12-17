"""Two-role walking matches, coevolution, and replay."""

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import pytest

from evc3d import cli
from evc3d.competition import _chase_pairs, evaluate_contest
from evc3d.genotype_io import load_genotype_from_json
from evc3d.light import eye_reading
from evc3d.match import build_match, evaluate_match
from evc3d.scene import prepare_scene, step_scene
from evc3d.web import _load
from helpers import make_definition

TASK = "walking_predator_prey"
WALKER = "examples/chaser_eye_graph.json"
BOX = "examples/single_root.json"


def _boxes(**options):
    box = load_genotype_from_json(BOX)
    match = build_match((box, box), make_definition(TASK, **options))
    assert match.start() == {}
    return match


@pytest.mark.parametrize("options", [
    {"arena_size": 0.0}, {"start_gap": -1}, {"arena_size": 2, "start_gap": 2},
    {"energy_weight": -1}, {"energy_weight": float("nan")}, {"opponents": 0},
    {"paired_chase_weight": -1}, {"paired_chase_weight": float("nan")},
    {"paired_chase_weight": float("inf")},
])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        make_definition(TASK, **options)


def test_walls_stop_both_roles_and_do_not_count_as_a_catch():
    match = _boxes(episode_seconds=1.5, arena_size=3, start_gap=.5)
    assert match.cube_body_id == -1
    a, b = match.contestants
    assert match.data.xpos[b.root_body_id, 0] - match.data.xpos[a.root_body_id, 0] == pytest.approx(.9)
    for c, sign in ((a, -1), (b, 1)):
        match.data.xfrc_applied[c.root_body_id, 0] = sign * 500
    outcome = match.run()
    assert not outcome.failures
    assert outcome.metrics[0]["mean_distance_gain"] < 0
    assert outcome.metrics[1]["mean_distance_gain"] > 0
    # Boxes can tip against the walls, so check their contacts directly.
    for wall, c, metrics in zip(("west", "east"), match.contestants, outcome.metrics):
        assert any(match.model.geom(wall).id in contact.geom and c.geom_ids[0] in contact.geom
                   for contact in match.data.contact)
        assert abs(match.data.xpos[c.root_body_id, 0]) < 1.5
        assert metrics["contact_fraction"] == metrics["contact_seconds"] == 0
        assert .9 < metrics["mean_separation"] < 2.6
        assert metrics["simulated_seconds"] == pytest.approx(1.5)


def test_contact_counts_time_once_per_physics_step_and_excludes_settling():
    match = _boxes(episode_seconds=.2, start_gap=0, disallow_collision=True)
    a, b = match.contestants
    # Press two flat faces together. MuJoCo generates several contact points.
    match.data.xfrc_applied[a.root_body_id, 0] = 150
    match.data.xfrc_applied[b.root_body_id, 0] = -150
    outcome = match.run()
    assert not outcome.failures
    for metrics in outcome.metrics:
        assert .95 < metrics["contact_fraction"] <= 1
        assert metrics["contact_seconds"] == pytest.approx(.2 * metrics["contact_fraction"])


def test_contact_distance_and_own_energy_affect_each_role():
    match = _boxes(episode_seconds=.1, start_gap=1)
    definition = match.definition
    predator, prey = match.run().metrics
    assert predator["mean_separation"] == pytest.approx(1.4)
    assert predator["contact_seconds"] == prey["contact_seconds"] == 0
    assert predator["mean_distance_gain"] == pytest.approx(0)
    assert prey["mean_distance_gain"] == pytest.approx(0)

    def score(own, **changes):
        return definition.fitness_callback(definition.config, dict(own, **changes), {})

    assert score(predator).match_score + score(prey).match_score == pytest.approx(1)
    assert score(predator).match_score <= .25
    for own, sign in ((predator, 1), (prey, -1)):
        partial = score(own, contact_fraction=.25)
        full = score(own, contact_fraction=1)
        assert sign * full.fitness > sign * partial.fitness > sign * score(own).fitness
        assert sign * score(own, mean_separation=.2).fitness > sign * score(own).fitness
        assert 0 < score(own, mean_distance_gain=.5).movement_bonus <= .05
        assert score(own, mean_distance_gain=-.5).movement_bonus == 0
        costly = score(own, control_energy=10000)
        assert costly.energy_penalty == pytest.approx(.01)
        assert score(own).fitness - costly.fitness == pytest.approx(.01)


def test_eyes_follow_opposing_centers_in_graph_and_neural_controllers():
    predator = load_genotype_from_json(WALKER)
    prey = load_genotype_from_json("examples/swimmer_eye_neural.json")
    for conn in prey.connections.values():
        if conn.motor_enabled:
            conn.neural_eye_w1 = ((0., 1., 0.),) * prey.neural_hidden_size
    match = build_match((predator, prey), make_definition(TASK))
    assert not match.start()
    model, data = match.model, match.data
    a, b = match.contestants
    slot, eye_a, channel, det_a = a.brain._light_sensors[0]
    eye_b, det_b = b.brain.eyes.eyes[0]
    readings = []
    for y in (-1., 1.):
        data.qpos[b.qpos_ids[1]] = y
        mujoco.mj_forward(model, data)
        match.apply_controls()
        for eye, det, other, actual in (
            (eye_a, det_a, b, a.brain.signals[slot]),
            (eye_b, det_b, a, b.brain.eyes.values[channel]),
        ):
            expected = eye_reading(data.xpos[eye], data.xmat[eye].reshape(3, 3),
                                   other.center_of_mass(model, data), det)
            assert actual == pytest.approx(expected[channel])
        readings.append((a.brain.signals[slot], b.brain.eyes.values[channel]))
    assert all(abs(x - y) > .1 for x, y in zip(*readings))


def test_view_and_score_step_the_same_two_controllers():
    walker = load_genotype_from_json(WALKER)
    definition = make_definition(TASK, episode_seconds=.1, pairing_seed=21)
    match = build_match((walker, walker), definition)
    assert not match.start()
    match.run()
    scene = prepare_scene(walker, definition)
    assert scene.root_body_id == match.contestants[0].root_body_id
    for _ in range(10):
        assert step_scene(scene, definition) is None
    np.testing.assert_allclose(scene.data.qpos, match.data.qpos)


def test_pairing_is_cross_role_balanced_and_reproducible():
    pairs = _chase_pairs(range(10), 5, 3, random.Random(2))
    assert pairs == _chase_pairs(range(10), 5, 3, random.Random(2))
    assert len(set(pairs)) == len(pairs) == 15
    assert all(a < 5 <= b for a, b in pairs)
    assert all(sum(i in pair for pair in pairs) == 3 for i in range(10))


@pytest.mark.parametrize("weight", [None, 0, .25])
def test_paired_chase_swaps_positions_and_preserves_each_role(weight):
    walker, box = map(load_genotype_from_json, (WALKER, BOX))
    definition = make_definition(TASK, opponents=1, episode_seconds=.7,
                                 pairing_seed=42, paired_chase_weight=weight)
    normal = evaluate_match(walker, box, definition)
    with ThreadPoolExecutor(2) as pool:
        actual = evaluate_contest([walker, box], definition, pool)
    if weight is None:
        assert tuple(actual) == normal
        return
    reverse = build_match((box, walker), definition)
    assert not reverse.start()
    prey, predator = reverse.run().metrics
    for metrics, is_predator in [(predator, True), (prey, False)]:
        metrics.update(predator=is_predator, mean_distance_gain=-metrics["mean_distance_gain"])
    for result, first, own, other in zip(actual, normal, (predator, prey), (prey, predator)):
        second = definition.fitness_callback(definition.config, own, other)
        bonus = weight * math.tanh((first.forward_distance - second.forward_distance) / 2)
        assert result.fitness == pytest.approx((first.fitness + second.fitness) / 2 + bonus)
        assert result.mean_distance_gain == pytest.approx(
            (first.mean_distance_gain + second.mean_distance_gain) / 2)
        assert result.control_energy == pytest.approx(
            (first.control_energy + second.control_energy) / 2)
    assert actual[0].match_score + actual[1].match_score == pytest.approx(1)


@pytest.mark.parametrize("weight", [None, 0.25])
def test_failed_opponent_is_replaced_from_its_role(weight):
    box = load_genotype_from_json(BOX)
    too_long = load_genotype_from_json(BOX)
    too_long.nodes["body"].size = (1.5, .1, .1)
    definition = make_definition(TASK, arena_size=3, opponents=1, episode_seconds=.1,
                                 paired_chase_weight=weight)
    assert evaluate_match(box, too_long, definition)[0] is None
    with ThreadPoolExecutor(2) as executor:
        results = evaluate_contest([box, box, box, too_long], definition, executor)
        with pytest.raises(ValueError, match="equal size"):
            evaluate_contest([box], definition, executor)
    assert results[-1].build_failed
    assert all(not item.build_failed for item in results[:-1])
    assert results[0].match_score == results[1].match_score < results[2].match_score


def test_chase_defaults_start_with_unmutated_cubes():
    args = cli.parse_args(["evolve", "--task", TASK])
    assert args.initial_mutations == 0
    assert (args.min_mutations, args.max_mutations) == (1, 5)
    assert args.eye_evolution and not args.disallow_topology_mutations
    assert args.prey_genotype is None
    cube = load_genotype_from_json(args.genotype)
    assert cube.control_mode == "graph"
    assert not cube.connections and len(cube.nodes) == 1
    root = cube.nodes[cube.root]
    assert root.shape == "box" and len(set(root.size)) == 1
    definition = make_definition(TASK)
    assert definition.config.body_count_weight == pytest.approx(.001)
    assert args.start_gap == definition.config.start_gap == 1
    match = build_match((cube, cube), definition)
    assert not match.start()
    a, b = match.contestants
    assert not a.builder.eyes and not b.builder.eyes and match.model.nu == 0
    centers = match.data.xpos[b.root_body_id, 0] - match.data.xpos[a.root_body_id, 0]
    assert centers - 2 * root.size[0] == pytest.approx(1)


def test_coevolution_keeps_roles_separate_and_replays_both(tmp_path, capsys):
    run = tmp_path / "chase"
    cli.main([
        "evolve", "--task", TASK, "--genotype", WALKER, "--prey-genotype", BOX,
        "--population-size", "2",
        "--elite-count", "1", "--opponents", "1", "--generations", "1",
        "--threads", "2", "--seed", "11", "--episode-seconds", ".1",
        "--paired-chase-weight", "0.25",
        "--initial-mutations", "0", "--max-mutations", "0", "--min-mutations", "0",
        "--arena-size", "6", "--energy-weight", "0.000002", "--output-dir", str(run),
    ])
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row["best_metrics"]["body_count"] == 6
        assert row["prey"]["best_metrics"]["body_count"] == 1
        assert row["best_metrics"]["energy_penalty"] == pytest.approx(
            2e-6 * row["best_metrics"]["control_energy"]
        )
    scene = _load(tmp_path, dict(source=dict(run="chase", key=1), task=TASK))
    assert scene.definition.config.arena_size == 6
    assert scene.definition.config.start_gap == 1
    assert scene.definition.config.paired_chase_weight == .25
    assert sum(item[2] == "b" for item in scene.initial()["geometry"]) == 1
    cli.main(["evaluate", "--task", TASK, "--genotype", str(run / "best_genotype.json"),
              "--opponent", str(run / "prey/best_genotype.json"), "--episode-seconds", ".1"])
    output = capsys.readouterr().out
    assert "Predator fitness:" in output and "Prey fitness:" in output
    assert "Contact seconds:" in output and "Mean separation (m):" in output
    config = run / "config.json"
    settings = json.loads(config.read_text())
    settings["start_gap"] = None
    config.write_text(json.dumps(settings))
    legacy = _load(tmp_path, dict(source=dict(run="chase", key=1), task=TASK))
    assert legacy.definition.config.start_gap == .75


def test_build_writes_the_arena_and_settled_pose(tmp_path):
    path = tmp_path / "pair.xml"
    cli.main(["build", "--task", TASK, "--genotype", WALKER, "--opponent", BOX, "--start-gap", ".4",
              "--arena-size", "5", "--output", str(path)])
    model = mujoco.MjModel.from_xml_path(str(path))
    scene = prepare_scene(load_genotype_from_json(WALKER),
                          make_definition(TASK, start_gap=.4, arena_size=5),
                          opponent=load_genotype_from_json(BOX))
    assert model.geom("east").pos[0] == pytest.approx(2.5)
    np.testing.assert_allclose(model.key("start").qpos, scene.data.qpos)
