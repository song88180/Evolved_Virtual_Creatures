"""Tests for evc3d.map_elites: descriptor axes, the archive, batches, and verification."""

from __future__ import annotations

import json
import math
import random

import pytest

from evc3d import map_elites
from evc3d.evolution_tasks import task_definition
from evc3d.genotype_io import genotype_to_dict, load_genotype_from_json
from evc3d.map_elites import (
    DEFAULT_BINS,
    Archive,
    DescriptorAxis,
    batch_summary,
    descriptor_axes,
    next_batch,
    numeric_result_fields,
    verify_candidates,
)
from evc3d.run_artifacts import save_archive
from helpers import GENOTYPE_PATH, FakeEvaluationResult, make_creature


def _archive(bins=(4, 4)):
    return Archive(
        (
            DescriptorAxis("body_count", 0.0, 4.0, bins[0]),
            DescriptorAxis("total_volume", 0.0, 1.0, bins[1]),
        )
    )


def _seed():
    return load_genotype_from_json(GENOTYPE_PATH)


class _SerialExecutor:
    def map(self, function, *iterables):
        return map(function, *iterables)


def test_axis_bins_values_and_clamps_outside_the_range():
    axis = DescriptorAxis("total_volume", 0.0, 1.0, 4)
    assert [axis.bin_index(value) for value in (0.0, 0.24, 0.25, 0.99)] == [0, 0, 1, 3]
    assert axis.bin_index(-5.0) == 0
    assert axis.bin_index(1.0) == 3
    assert axis.bin_index(7.0) == 3
    assert axis.bin_bounds(1) == pytest.approx((0.25, 0.5))


@pytest.mark.parametrize("low,high,bins", [(1.0, 1.0, 4), (2.0, 1.0, 4), (0.0, math.inf, 4), (0.0, 1.0, 0)])
def test_axis_rejects_bad_ranges_and_bin_counts(low, high, bins):
    with pytest.raises(ValueError):
        DescriptorAxis("body_count", low, high, bins)


def test_default_body_count_axis_gives_each_count_its_own_bin():
    (axis,) = descriptor_axes(["body_count"], task_definition("walking_x").result_type)
    assert [axis.bin_index(count) for count in (1, 2, 20, 21, 150)] == [0, 1, 19, 19, 19]


def test_numeric_result_fields_lists_task_metrics_without_fitness_or_flags():
    names = numeric_result_fields(task_definition("walking_x").result_type)
    assert {"body_count", "total_volume", "mean_angular_speed", "mean_upright_error"} <= set(names)
    assert "fitness" not in names
    assert "build_failed" not in names and "failure_reason" not in names
    assert "target_reached_fraction" in numeric_result_fields(
        task_definition("swimming_target").result_type
    )


def test_descriptor_axes_uses_default_bins_and_ranges():
    axes = descriptor_axes(["body_count", "total_volume"], task_definition("swimming_x").result_type)
    assert [(axis.name, axis.low, axis.high, axis.bins) for axis in axes] == [
        ("body_count", 1.0, 21.0, DEFAULT_BINS),
        ("total_volume", 0.0, 1.0, DEFAULT_BINS),
    ]


def test_descriptor_axes_accepts_explicit_bins_and_ranges():
    result_type = task_definition("walking_x").result_type
    axes = descriptor_axes(
        ["body_count", "mean_angular_speed"], result_type, bins=[5, 8], ranges=[(1, 11), (0, 2)]
    )
    assert [(axis.low, axis.high, axis.bins) for axis in axes] == [(1, 11, 5), (0, 2, 8)]
    assert [axis.bins for axis in descriptor_axes(["body_count", "total_volume"], result_type, bins=[7])] == [7, 7]


@pytest.mark.parametrize(
    "names,kwargs,message",
    [
        (["wingspan"], {}, "unknown descriptor"),
        (["fitness"], {}, "unknown descriptor"),
        (["body_count", "body_count"], {}, "must not repeat"),
        ([], {}, "at least one"),
        (["mean_angular_speed"], {}, "no default range"),
        (["body_count", "total_volume"], {"bins": [2, 3, 4]}, "bin count"),
        (["body_count", "total_volume"], {"ranges": [(0, 1)]}, "one LOW:HIGH"),
    ],
)
def test_descriptor_axes_rejects_bad_settings(names, kwargs, message):
    with pytest.raises(ValueError, match=message):
        descriptor_axes(names, task_definition("walking_x").result_type, **kwargs)


def test_archive_fills_empty_cells_and_keeps_the_fitter_occupant():
    archive = _archive()
    seed = _seed()
    first = make_creature(seed, 1.0, body_count=1, total_volume=0.1)
    assert archive.insert(first) == (1, 0)
    assert archive.insert(make_creature(seed, 0.5, body_count=1, total_volume=0.2)) is None
    assert archive.cells[(1, 0)] is first
    better = make_creature(seed, 2.0, body_count=1, total_volume=0.2)
    assert archive.insert(better) == (1, 0)
    assert archive.cells[(1, 0)] is better
    # Equal fitness does not displace the occupant.
    assert archive.insert(make_creature(seed, 2.0, body_count=1, total_volume=0.0)) is None


@pytest.mark.parametrize(
    "fitness,fields",
    [
        (5.0, {"build_failed": True}),
        (5.0, {"disqualified": True}),
        (math.nan, {}),
        (math.inf, {}),
        (5.0, {"total_volume": math.nan}),
    ],
)
def test_archive_rejects_failed_disqualified_and_non_finite_creatures(fitness, fields):
    archive = _archive()
    creature = make_creature(_seed(), fitness, **({"body_count": 2, "total_volume": 0.3} | fields))
    assert not archive.would_improve(creature)
    assert archive.insert(creature) is None
    assert not archive.cells


def test_archive_statistics_and_parent_sampling():
    archive = _archive()
    seed = _seed()
    changed = archive.insert_all(
        [
            make_creature(seed, 1.0, body_count=1, total_volume=0.1),
            make_creature(seed, 3.0, body_count=3, total_volume=0.9),
            make_creature(seed, -0.5, body_count=3, total_volume=0.6),
            make_creature(seed, 4.0, body_count=1, total_volume=0.1),
        ]
    )
    assert changed == [(1, 0), (3, 3), (3, 2)]
    assert archive.size == 16
    assert archive.coverage() == pytest.approx(3 / 16)
    assert archive.qd_score() == pytest.approx(6.5)
    assert archive.best().fitness == 4.0
    rng = random.Random(0)
    sampled = {id(archive.sample_parent(rng)) for _ in range(100)}
    assert sampled == {id(creature) for creature in archive.cells.values()}
    with pytest.raises(ValueError):
        _archive().sample_parent(rng)


def test_next_batch_breeds_mutated_children_of_archive_members():
    archive = _archive()
    seed = _seed()
    archive.insert(make_creature(seed, 1.0, body_count=1, total_volume=0.1))
    children = next_batch(archive, 6, 1, 2, random.Random(3), seed)
    assert len(children) == 6
    parent = genotype_to_dict(seed)
    assert all(genotype_to_dict(child) != parent for child in children)
    # The archive member itself is never changed.
    assert genotype_to_dict(archive.cells[(1, 0)].genotype) == parent


def test_next_batch_is_reproducible_and_falls_back_while_the_archive_is_empty():
    seed = _seed()
    first = next_batch(_archive(), 3, 0, 1, random.Random(9), seed)
    second = next_batch(_archive(), 3, 0, 1, random.Random(9), seed)
    assert [genotype_to_dict(g) for g in first] == [genotype_to_dict(g) for g in second]
    # Zero-mutation draws are raised to one so children still differ.
    assert all(genotype_to_dict(child) != genotype_to_dict(seed) for child in first)


def test_verify_candidates_rescores_only_creatures_that_would_enter(monkeypatch):
    archive = _archive()
    seed = _seed()
    archive.insert(make_creature(seed, 5.0, body_count=1, total_volume=0.1))
    calls = []

    def fake_evaluate(genotype, definition):
        calls.append(genotype)
        return make_creature(genotype, 0.25, body_count=2, total_volume=0.1)

    monkeypatch.setattr(map_elites, "_evaluate_creature", fake_evaluate)
    loser = make_creature(seed, 1.0, body_count=1, total_volume=0.1)
    entrant = make_creature(next_batch(archive, 1, 1, 1, random.Random(1), seed)[0], 9.0,
                            body_count=2, total_volume=0.1)
    failed = make_creature(seed, 9.0, body_count=3, total_volume=0.1, build_failed=True)
    simulations = verify_candidates(archive, [loser, entrant, failed], None, _SerialExecutor())
    assert simulations == 1 and calls == [entrant.genotype]
    assert entrant.fitness == 0.25
    assert loser.fitness == 1.0 and failed.fitness == 9.0


def test_batch_summary_reports_batch_and_archive():
    archive = _archive()
    seed = _seed()
    batch = [
        make_creature(seed, 2.0, body_count=2, total_volume=0.1),
        make_creature(seed, 0.0, body_count=2, total_volume=0.1, build_failed=True),
    ]
    changed = archive.insert_all(batch)
    summary = batch_summary(4, archive, batch, changed)
    assert summary["generation"] == 4
    assert summary["best_fitness"] == 2.0 and summary["mean_fitness"] == 1.0
    assert summary["build_failures"] == 1
    assert summary["archive_filled"] == 1 and summary["archive_size"] == 16
    assert summary["cells_changed"] == 1
    assert summary["best_ever_fitness"] == 2.0
    json.dumps(summary)


def test_save_archive_writes_index_and_cell_genotypes(tmp_path):
    archive = _archive()
    seed = _seed()
    archive.insert_all(
        [
            make_creature(seed, 1.0, body_count=1, total_volume=0.1),
            make_creature(seed, 2.0, body_count=3, total_volume=0.8),
        ]
    )
    save_archive(tmp_path, archive)
    index = json.loads((tmp_path / "archive" / "archive.json").read_text())
    assert [axis["name"] for axis in index["axes"]] == ["body_count", "total_volume"]
    assert index["filled"] == 2 and index["size"] == 16
    assert [entry["cell"] for entry in index["cells"]] == [[1, 0], [3, 3]]
    assert index["cells"][1]["bounds"] == [[3.0, 4.0], [0.75, 1.0]]
    for entry in index["cells"]:
        saved = load_genotype_from_json(tmp_path / "archive" / entry["genotype"])
        assert json.dumps(genotype_to_dict(saved)) == json.dumps(genotype_to_dict(seed))


def test_fake_result_is_a_valid_descriptor_source():
    # Guards the helper the tests above rely on.
    assert "body_count" in numeric_result_fields(FakeEvaluationResult)
