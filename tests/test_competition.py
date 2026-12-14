"""Tests for evc3d.competition and the contest path of evc3d.evolution."""

import copy
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from evc3d import evolution
from evc3d.competition import evaluate_contest, pairing_rounds
from evc3d.genotype_io import load_genotype_from_json
from helpers import make_definition

NEURAL_PATH = "examples/example_genotype_neural.json"


def _definition(**overrides):
    return make_definition("walking_cube", episode_seconds=1.5, **overrides)


def _population(size, seed=1):
    return evolution.initial_population(
        load_genotype_from_json(NEURAL_PATH),
        size,
        initial_mutations=2,
        rng=random.Random(seed),
    )


@pytest.fixture(scope="module")
def executor():
    with ThreadPoolExecutor(max_workers=2) as pool:
        yield pool


# --- pairing ------------------------------------------------------------------


@pytest.mark.parametrize("count", (2, 6, 7))
def test_every_creature_plays_once_per_round_and_never_itself(count):
    matches = pairing_rounds(count, 3, random.Random(0))
    plays = [0] * count
    for first, second in matches:
        assert first != second
        plays[first] += 1
        plays[second] += 1
    assert len(matches) == 3 * ((count + 1) // 2)
    assert all(times >= 3 for times in plays)
    # With an even count each creature plays exactly once per round.
    if count % 2 == 0:
        assert plays == [3] * count


def test_pairing_is_reproducible_and_varies_with_the_seed():
    assert pairing_rounds(8, 2, random.Random(5)) == pairing_rounds(8, 2, random.Random(5))
    assert pairing_rounds(8, 2, random.Random(5)) != pairing_rounds(8, 2, random.Random(6))


def test_sides_are_assigned_at_random():
    matches = pairing_rounds(20, 5, random.Random(0))
    firsts = sum(first < second for first, second in matches)
    assert 0 < firsts < len(matches)


def test_a_lone_creature_plays_itself():
    assert pairing_rounds(1, 2, random.Random(0)) == [(0, 0), (0, 0)]


# --- scoring a population --------------------------------------------------------


def test_contest_scores_every_creature_with_the_task_result(executor):
    definition = _definition(opponents=2)
    population = _population(4)
    results = evaluate_contest(population, definition, executor)
    assert len(results) == 4
    assert all(isinstance(r, definition.result_type) for r in results)
    assert not any(r.build_failed or r.disqualified for r in results)
    # Every match hands out two points, so fitness stays near 1 (before penalties).
    assert all(0.0 < r.match_score < 2.0 for r in results)


def test_contest_scores_are_reproducible_from_the_pairing_seed(executor):
    definition = _definition(opponents=2, pairing_seed=3)
    population = _population(4)
    first = evaluate_contest(population, definition, executor)
    again = evaluate_contest(population, definition, executor)
    assert [r.fitness for r in first] == [r.fitness for r in again]


def test_an_unbuildable_creature_is_failed_without_hurting_the_others(executor):
    definition = _definition(opponents=2)
    population = _population(4)
    broken = copy.deepcopy(population[1])
    broken.nodes[broken.root].size = (1e-4, 1e-4, 1e-4)
    population[1] = broken
    results = evaluate_contest(population, definition, executor)
    assert results[1].build_failed
    assert results[1].fitness == definition.config.build_failure_fitness
    assert not any(r.build_failed for i, r in enumerate(results) if i != 1)


def test_a_population_of_one_plays_itself(executor):
    results = evaluate_contest(_population(1), _definition(opponents=1), executor)
    assert len(results) == 1 and not results[0].build_failed


def test_evaluate_population_scores_contests_by_matches(executor):
    definition = _definition(opponents=1)
    population = _population(4)
    flags = [False, True, True, True]
    evaluated = evolution.evaluate_population(
        population, definition, executor, changed_by_mutation=flags
    )
    assert [c.genotype for c in evaluated] == population
    assert [c.changed_by_mutation for c in evaluated] == flags
    assert all(c.result.fitness == c.fitness for c in evaluated)
    assert all(hasattr(c.result, "match_score") for c in evaluated)
