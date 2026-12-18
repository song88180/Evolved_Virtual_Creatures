"""Score a population by matches between its creatures.

In a contest task (``RolloutPolicy.contest``) fitness depends on the
opponent, so a generation is scored together: every creature plays
``config.opponents`` matches (``evc3d.match``), each against a different
creature of the same generation, and its fitness is the mean of its results.
This is the "random pairing" pattern of Sims (1994), which costs
``opponents * N / 2`` matches for ``N`` creatures.

For predator and prey the first half of the population are predators and
the second half prey. Only opposite roles meet. A paired chase plays
twice per opponent, exchanging starting positions in the second trial.
Symmetric contests shuffle the creatures and pair neighbors, so each plays
once per round (with an odd count, one creature plays twice) and the
starting sides are drawn at random. The pairing is seeded by
``config.pairing_seed``, so a generation is reproducible.
"""

from __future__ import annotations

import random
from concurrent.futures import Executor
from dataclasses import replace
from itertools import repeat

from .evaluation import average_results, check_buildable
from .evolution_tasks.shared import EvaluationResult, TaskDefinition
from .genotype import Genotype
from .match import evaluate_match


def pairing_rounds(
    count: int, rounds: int, rng: random.Random
) -> list[tuple[int, int]]:
    """Matches ``(first, second)`` over ``count`` creatures, ``rounds`` per creature.

    ``first`` starts on the -X side. A creature never meets itself unless it is
    the only one.
    """
    matches: list[tuple[int, int]] = []
    for _ in range(rounds):
        order = list(range(count))
        rng.shuffle(order)
        if len(order) % 2:
            order.append(order[0])
        for index in range(0, len(order), 2):
            pair = (order[index], order[index + 1])
            matches.append(pair if rng.random() < 0.5 else pair[::-1])
    return matches


def _chase_pairs(playable, split, rounds, rng):
    """Rotate one shuffled pool against the other, repeating only when necessary."""
    predators = [i for i in playable if i < split]
    prey = [i for i in playable if i >= split]
    if not predators or not prey:
        return []
    rng.shuffle(predators)
    rng.shuffle(prey)
    # If screening leaves unequal counts, cycle the smaller pool. Everyone
    # plays at least once per round, and extra matches are shared evenly.
    smaller, larger = sorted((predators, prey), key=len)
    matches = []
    for r in range(rounds):
        for i, creature in enumerate(larger):
            rival = smaller[(i + r) % len(smaller)]
            pair = (creature, rival) if larger is predators else (rival, creature)
            matches.append(pair)
    return matches


def evaluate_contest(
    population: list[Genotype],
    definition: TaskDefinition,
    executor: Executor,
) -> list[EvaluationResult]:
    """Return each genotype's task result, in order, from its matches.

    A creature that cannot be built is scored as failed and does not play. One
    that fails in any of its matches (unstable, a disallowed self-collision) has
    that failure as its result. Otherwise its result averages its matches; one
    that played none tries a replacement. For predator-prey, supply equal
    halves, predators first. Replacements also come from the opposite role.
    """
    config = definition.config
    chase = definition.rollout_policy.predator_prey
    split = len(population) // 2
    if chase and len(population) % 2:
        raise ValueError("Predator and prey populations must have equal size")
    screened = list(executor.map(_screen, population, repeat(definition)))
    results: list[EvaluationResult | None] = [
        definition.failed_task_callback(config, item) if isinstance(item, str) else None
        for item in screened
    ]
    playable = [index for index, item in enumerate(screened) if not isinstance(item, str)]

    rng = random.Random(config.pairing_seed)
    if chase:
        matches = _chase_pairs(playable, split, config.opponents, rng)
    else:
        matches = [
            (playable[first], playable[second])
            for first, second in pairing_rounds(len(playable), config.opponents, rng)
        ] if playable else []
    played = list(
        executor.map(
            _play_match,
            [population[first] for first, _ in matches],
            [population[second] for _, second in matches],
            repeat(definition),
        )
    )
    by_creature: dict[int, list[EvaluationResult]] = {index: [] for index in playable}
    for (first, second), pair in zip(matches, played):
        for index, result in zip((first, second), pair):
            if result is not None:
                by_creature[index].append(result)

    for index in playable:
        match_results = by_creature[index]
        if not match_results and chase:
            # Never fill a missing role with a clone of the other role.
            for rival in playable:
                if (index < split) == (rival < split):
                    continue
                if any(r.build_failed or r.disqualified for r in by_creature[rival]):
                    continue
                a, b = sorted((index, rival))
                pair = _play_match(population[a], population[b], definition)
                result, other = pair if index == a else pair[::-1]
                if other is not None and not by_creature[rival]:
                    by_creature[rival].append(other)
                if result is not None:
                    match_results.append(result)
                    break
            if not match_results:
                results[index] = definition.failed_task_callback(config, "No playable opponent.")
                continue
        elif not match_results:
            match_results = [_play_match(population[index], population[index], definition)[0]]
        failed = next(
            (item for item in match_results if item.build_failed or item.disqualified),
            None,
        )
        results[index] = failed or average_results(match_results)
    return results


def _screen(genotype: Genotype, definition: TaskDefinition):
    """``None`` if the genotype builds within the task's limits, else the reason."""
    try:
        outcome = check_buildable(genotype, definition)
    except Exception as error:
        return str(error)
    return outcome if isinstance(outcome, str) else None


def _play_match(
    genotype_a: Genotype, genotype_b: Genotype, definition: TaskDefinition
) -> tuple:
    """One match, returning the task failure result for both if simulation raises."""
    try:
        if getattr(definition.config, "paired_chase_weight", None) is not None:
            return _paired_chase(genotype_a, genotype_b, definition)
        return evaluate_match(genotype_a, genotype_b, definition)
    except Exception as error:
        failed = definition.failed_task_callback(definition.config, str(error))
        return failed, failed


def _paired_chase(predator, prey, definition):
    """Swap starting sides while preserving roles, orientations and eye signals."""
    def swap(metrics):
        # Match labels the creature on the left as the pursuer. Its distance
        # gain measures closure, which has the opposite sign for escape.
        return dict(
            metrics, predator=not metrics["predator"],
            mean_distance_gain=-metrics["mean_distance_gain"],
        )

    def reverse_roles(config, own, other):
        return definition.fitness_callback(config, swap(own), swap(other))

    normal = evaluate_match(predator, prey, definition)
    reversed_task = replace(definition, fitness_callback=reverse_roles)
    reverse = evaluate_match(prey, predator, reversed_task)[::-1]
    return tuple(
        _combine_chases(a, b, definition.config.paired_chase_weight)
        for a, b in zip(normal, reverse)
    )


def _combine_chases(a, b, weight):
    from .evolution_tasks.walking_predator_prey import _score_response

    for result in (a, b):
        if result is not None and (result.build_failed or result.disqualified):
            return result
    if a is None or b is None:
        return None
    return _score_response(average_results([a, b]), a.forward_distance, b.forward_distance, weight)
