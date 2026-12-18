"""MAP-Elites, a quality-diversity alternative to the generational GA.

Instead of one population ranked by fitness, MAP-Elites keeps an *archive*:
a grid over a few *descriptors* (numbers saying what kind of creature it is,
such as ``body_count`` and ``total_volume``), holding the fittest creature
found for every cell. Each batch picks parents uniformly from the filled
cells, mutates them, scores the children, and a child takes a cell only when
the cell is empty or the child is fitter than its occupant. The result is the
best creature of each kind, not just one overall winner (Mouret & Clune 2015).

Descriptors are numeric fields of the task's result type, so every metric a
task reports can be one. Values outside an axis range fall into its first or
last bin. Failed builds, disqualified creatures, and non-finite values never
enter the archive. Contest tasks cannot use MAP-Elites: their fitness is
relative to each generation's opponents, so archive scores would not compare.
"""

from __future__ import annotations

import copy
from concurrent.futures import Executor
from dataclasses import dataclass, field, fields
import math
from itertools import repeat
import random
from statistics import mean
from typing import Any, Sequence

from .evolution import EvaluatedCreature, _evaluate_creature, genotype_key, mutate_quietly
from .evolution_tasks.shared import TaskDefinition
from .genotype import Genotype
from .genotype_io import genotype_to_dict

DEFAULT_DESCRIPTORS = ("body_count", "total_volume")
DEFAULT_BINS = 20
# Ranges for descriptors that need no --descriptor-ranges. Body counts 1..20
# get one bin each (20 and more share the last); volumes in m^3.
DEFAULT_DESCRIPTOR_RANGES = {
    "body_count": (1.0, 21.0),
    "actuator_count": (0.0, 40.0),
    "total_volume": (0.0, 1.0),
}
# Tries to make a child that differs from its parent: an unchanged copy of an
# archive member cannot improve its cell, so evaluating it would be wasted.
MAX_MUTATION_ATTEMPTS = 10


@dataclass(frozen=True)
class DescriptorAxis:
    """One archive dimension: a result field split into equal-width bins."""

    name: str
    low: float
    high: float
    bins: int = DEFAULT_BINS

    def __post_init__(self) -> None:
        if self.bins < 1:
            raise ValueError(f"descriptor {self.name!r} needs at least 1 bin")
        if not (math.isfinite(self.low) and math.isfinite(self.high)) or self.high <= self.low:
            raise ValueError(
                f"descriptor {self.name!r} range must be finite with high > low, "
                f"got {self.low}:{self.high}"
            )

    def bin_index(self, value: float) -> int:
        """Return the bin holding ``value``, clamping values outside the range."""
        fraction = (value - self.low) / (self.high - self.low)
        return min(max(int(math.floor(fraction * self.bins)), 0), self.bins - 1)

    def bin_bounds(self, index: int) -> tuple[float, float]:
        """Return the ``[low, high)`` value range of bin ``index``."""
        width = (self.high - self.low) / self.bins
        return self.low + index * width, self.low + (index + 1) * width


def numeric_result_fields(result_type: type) -> list[str]:
    """Return the int or float fields of a result dataclass, usable as descriptors."""
    names = []
    for item in fields(result_type):
        annotation = item.type if isinstance(item.type, str) else getattr(
            item.type, "__name__", str(item.type)
        )
        annotation = annotation.replace(" ", "").replace("Optional[", "").rstrip("]")
        if annotation in {"int", "float", "float|None", "int|None"}:
            names.append(item.name)
    return [name for name in names if name != "fitness"]


def descriptor_axes(
    names: Sequence[str],
    result_type: type,
    bins: Sequence[int] | None = None,
    ranges: Sequence[tuple[float, float]] | None = None,
) -> tuple[DescriptorAxis, ...]:
    """Resolve descriptor names, bin counts, and ranges into archive axes.

    ``bins`` holds one count for every axis or one per name (default
    ``DEFAULT_BINS``). ``ranges`` holds one ``(low, high)`` per name; without
    it each name needs an entry in ``DEFAULT_DESCRIPTOR_RANGES``.
    """
    names = list(names)
    if not names:
        raise ValueError("at least one descriptor is needed")
    if len(set(names)) != len(names):
        raise ValueError("descriptors must not repeat")
    allowed = numeric_result_fields(result_type)
    for name in names:
        if name not in allowed:
            raise ValueError(
                f"unknown descriptor {name!r} for this task; choose from: "
                + ", ".join(allowed)
            )
    if bins is None:
        bins = [DEFAULT_BINS]
    bins = list(bins)
    if len(bins) == 1:
        bins = bins * len(names)
    if len(bins) != len(names):
        raise ValueError("give one bin count, or one per descriptor")
    if ranges is None:
        missing = [name for name in names if name not in DEFAULT_DESCRIPTOR_RANGES]
        if missing:
            raise ValueError(
                "no default range for " + ", ".join(missing)
                + "; give one LOW:HIGH per descriptor"
            )
        ranges = [DEFAULT_DESCRIPTOR_RANGES[name] for name in names]
    ranges = list(ranges)
    if len(ranges) != len(names):
        raise ValueError("give one LOW:HIGH range per descriptor")
    return tuple(
        DescriptorAxis(name, float(low), float(high), int(count))
        for name, (low, high), count in zip(names, ranges, bins)
    )


@dataclass
class Archive:
    """The MAP-Elites grid: the fittest creature found for each descriptor cell.

    ``cells`` maps a tuple of bin indices (one per axis) to its occupant.
    """

    axes: tuple[DescriptorAxis, ...]
    cells: dict[tuple[int, ...], EvaluatedCreature] = field(default_factory=dict)

    @property
    def size(self) -> int:
        """Total number of cells in the grid."""
        return math.prod(axis.bins for axis in self.axes)

    def descriptor(self, creature: EvaluatedCreature) -> tuple[float, ...] | None:
        """Return the creature's descriptor values, or ``None`` if it may not enter."""
        if creature.build_failed or creature.disqualified:
            return None
        if not math.isfinite(creature.fitness):
            return None
        values = []
        for axis in self.axes:
            value = getattr(creature.result, axis.name, None)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            if not math.isfinite(value):
                return None
            values.append(float(value))
        return tuple(values)

    def cell_of(self, creature: EvaluatedCreature) -> tuple[int, ...] | None:
        """Return the cell the creature belongs to, or ``None`` if it may not enter."""
        values = self.descriptor(creature)
        if values is None:
            return None
        return tuple(axis.bin_index(value) for axis, value in zip(self.axes, values))

    def would_improve(self, creature: EvaluatedCreature) -> bool:
        """Whether inserting the creature would fill or improve its cell."""
        cell = self.cell_of(creature)
        if cell is None:
            return False
        occupant = self.cells.get(cell)
        return occupant is None or creature.fitness > occupant.fitness

    def insert(self, creature: EvaluatedCreature) -> tuple[int, ...] | None:
        """Place the creature if it fills or improves its cell; return that cell."""
        if not self.would_improve(creature):
            return None
        cell = self.cell_of(creature)
        self.cells[cell] = creature
        return cell

    def insert_all(self, creatures: Sequence[EvaluatedCreature]) -> list[tuple[int, ...]]:
        """Insert creatures in order; return the distinct cells that changed."""
        changed: dict[tuple[int, ...], None] = {}
        for creature in creatures:
            cell = self.insert(creature)
            if cell is not None:
                changed[cell] = None
        return list(changed)

    def best(self) -> EvaluatedCreature | None:
        """Return the fittest creature in the archive (``None`` while empty)."""
        if not self.cells:
            return None
        return max(self.cells.values(), key=lambda creature: creature.fitness)

    def coverage(self) -> float:
        """Fraction of cells filled."""
        return len(self.cells) / self.size

    def qd_score(self) -> float:
        """Sum of the occupants' fitness, the usual measure of archive quality."""
        return math.fsum(creature.fitness for creature in self.cells.values())

    def sample_parent(self, rng: random.Random) -> EvaluatedCreature:
        """Pick an occupant uniformly at random."""
        if not self.cells:
            raise ValueError("cannot sample a parent from an empty archive")
        return rng.choice(list(self.cells.values()))


def next_batch(
    archive: Archive,
    batch_size: int,
    min_mutations: int,
    max_mutations: int,
    rng: random.Random,
    fallback_parent: Genotype,
    **mutation_kwargs: Any,
) -> list[Genotype]:
    """Breed ``batch_size`` children from parents drawn uniformly from the archive.

    Each child gets ``min_mutations``..``max_mutations`` mutations (at least
    one), redrawn up to ``MAX_MUTATION_ATTEMPTS`` times until it differs from
    its parent. While the archive is empty (every creature so far failed),
    parents are ``fallback_parent``. ``mutation_kwargs`` are passed to
    ``mutate_quietly``.
    """
    children = []
    for _ in range(batch_size):
        parent = (
            archive.sample_parent(rng).genotype if archive.cells else fallback_parent
        )
        parent_snapshot = genotype_to_dict(parent)
        child = copy.deepcopy(parent)
        for _attempt in range(MAX_MUTATION_ATTEMPTS):
            child = copy.deepcopy(parent)
            count = max(1, rng.randint(min_mutations, max_mutations))
            mutate_quietly(child, count, rng, **mutation_kwargs)
            if genotype_to_dict(child) != parent_snapshot:
                break
        children.append(child)
    return children


def verify_candidates(
    archive: Archive,
    evaluated: list[EvaluatedCreature],
    verification_definition: TaskDefinition,
    executor: Executor,
) -> int:
    """Re-score with finer physics every creature that would enter the archive.

    Coarse physics can reward motion that only integration error makes
    effective (see ``evolution.verify_leading_creatures``). Only creatures
    that would fill or improve a cell by their coarse score are re-scored,
    each distinct genotype once; their results are replaced in place, so
    archive occupants always hold verified scores. Returns the number of
    simulations run.
    """
    pending = [creature for creature in evaluated if archive.would_improve(creature)]
    if not pending:
        return 0
    keys = [genotype_key(creature.genotype) for creature in pending]
    unique = {key: creature.genotype for key, creature in zip(keys, pending)}
    results = executor.map(
        _evaluate_creature, list(unique.values()), repeat(verification_definition)
    )
    verified = {key: scored.result for key, scored in zip(unique, results)}
    for key, creature in zip(keys, pending):
        creature.result = verified[key]
    return len(unique)


def batch_summary(
    generation: int,
    archive: Archive,
    evaluated: list[EvaluatedCreature],
    changed_cells: Sequence[tuple[int, ...]],
) -> dict[str, Any]:
    """Summarize one batch and the archive for logging and ``metrics.jsonl``.

    ``best_fitness`` and ``mean_fitness`` describe the batch, like a GA
    generation; the ``archive_*`` and ``best_ever_*`` keys describe the archive.
    """
    batch_best = max(evaluated, key=lambda creature: creature.fitness)
    archive_best = archive.best()
    summary = {
        "generation": generation,
        "algorithm": "map-elites",
        "batch_size": len(evaluated),
        "best_fitness": batch_best.fitness,
        "mean_fitness": mean(creature.fitness for creature in evaluated),
        "build_failures": sum(1 for creature in evaluated if creature.build_failed),
        "disqualifications": sum(1 for creature in evaluated if creature.disqualified),
        "cells_changed": len(changed_cells),
        "archive_filled": len(archive.cells),
        "archive_size": archive.size,
        "coverage": archive.coverage(),
        "qd_score": archive.qd_score(),
        "best_metrics": batch_best.metrics_dict(),
    }
    if archive_best is not None:
        summary["best_ever_fitness"] = archive_best.fitness
        summary["archive_mean_fitness"] = mean(
            creature.fitness for creature in archive.cells.values()
        )
        summary["best_ever_body_count"] = archive_best.result.body_count
        summary["best_ever_metrics"] = archive_best.metrics_dict()
    return summary
