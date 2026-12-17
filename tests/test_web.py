"""Coverage for the two shared simulation paths and read-only run browser."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from evc3d.cli import parse_args
from evc3d.evolution_tasks import task_definition, task_names
from evc3d.web import _catalog, _history, _load, _preview
from evc3d.web_scene import WebScene, _read_upload

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / "docs" / "simulator" / "gallery"


def test_serve_cli():
    args = parse_args(["serve"])
    assert (args.host, args.port, args.runs) == ("127.0.0.1", 8080, Path("runs"))
    with pytest.raises(SystemExit):
        parse_args(["serve", "--port", "65536"])


@pytest.mark.parametrize("task", task_names())
def test_scene_for_all_tasks(task, tmp_path):
    genotype = json.loads((GALLERY / "ray.json").read_text())
    if task == "walking_cube":
        genotype = json.loads((GALLERY / "cube.json").read_text())
    elif task == "walking_predator_prey":
        genotype = json.loads((ROOT / "examples" / "chaser_eye_graph.json").read_text())
    elif task == "walking_jump":
        # The swimming ray keeps moving throughout the settling timeout.
        genotype = json.loads((ROOT / "examples" / "jumper_sine.json").read_text())
    session = _load(tmp_path, {"source": {"genotype": genotype}, "task": task})
    initial = session.initial()
    assert len(initial["geometry"]) == len(initial["poses"]) > 0
    if task == "walking_cube":
        assert {item[2] for item in initial["geometry"]} == {"a", "b", "cube"}
    if task == "walking_predator_prey":
        assert {item[2] for item in initial["geometry"]} == {"a", "b", "wall"}
    if task.endswith("_target"):
        assert session.advance(0, [2, 1, 3])["light"] == [2, 1, 3]
    else:
        with pytest.raises(ValueError):
            session.advance(0, [2, 1, 3])
    frame = session.advance(2)
    assert frame["time"] == pytest.approx(initial["dt"] * 2)
    assert len(frame["signals"]) == initial["motors"]
    json.dumps([initial, frame], allow_nan=False)
    with pytest.raises(ValueError):
        session.advance(26)


def test_sine_upload_session_isolation():
    upload = json.loads((GALLERY / "ray.json").read_text())
    upload["control_mode"] = "sine"
    genotype = _read_upload(upload)
    task = task_definition("swimming_x")
    a, b = WebScene(task, genotype), WebScene(task, genotype)
    assert a.initial()["mode"] == "sine"
    a.advance(3)
    assert b.initial()["time"] == 0


@pytest.mark.parametrize("task, specimen, role", [
    ("swimming_target", "ray", "a"), ("walking_target", "walker", "a"),
    ("flying_x", "racer", "a"), ("walking_cube", "cube", "b"),
])
def test_drag_translates_one_creature_while_paused(task, specimen, role):
    genotype = _read_upload(json.loads((GALLERY / (specimen + ".json")).read_text()))
    session = WebScene(task_definition(task), genotype)
    initial = session.initial()
    x, y, z = initial["roots"][role]
    destination = [x + .3, y + .2, z + .4]
    frame = session.advance(0, move=dict(role=role, position=destination))
    assert frame["time"] == 0
    assert frame["roots"][role] == pytest.approx(destination)
    assert frame["light"] == initial["light"]
    for spec, before, after in zip(initial["geometry"], initial["poses"], frame["poses"]):
        if spec[2] == role:
            assert after == pytest.approx([before[0]+.3, before[1]+.2, before[2]+.4, *before[3:]],
                                          abs=1e-6)
        else:
            assert after == before
    assert session.advance(1)["time"] == pytest.approx(initial["dt"])


def test_drag_respects_floor_and_rejects_bad_requests():
    genotype = _read_upload(json.loads((GALLERY / "walker.json").read_text()))
    session = WebScene(task_definition("walking_target"), genotype)
    floor = session.initial()["floor"]
    frame = session.advance(0, move=dict(role="a", position=[0, 0, -100]))
    assert frame["center"][2] > floor
    for role, pos in [("cube", [1, 2, 3]), ("b", [1, 2, 3]), ("a", [1, 2]),
                      ("a", [0, 0, float("nan")]), ("a", [0, 1e6, 0])]:
        with pytest.raises(ValueError):
            session.advance(0, move=dict(role=role, position=pos))
    assert session.advance(0)["center"] == frame["center"]


def test_nested_runs_and_incomplete_metrics(tmp_path):
    directory = tmp_path / "batch" / "seed1"
    checkpoints = directory / "generation_bests"
    checkpoints.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(dict(
        task="walking_x", physics_substeps=2, seed=1, generations=10,
        gradual_gravity_change=[-1, -9],
    )))
    for name in ("best_genotype", "latest_best_genotype", "generation_bests/generation_0005"):
        (directory / (name + ".json")).write_bytes((GALLERY / "racer.json").read_bytes())
    (directory / "metrics.jsonl").write_text(
        '{"generation":5,"best_fitness":1.2,"mean_fitness":0.5}\n{"generation":'
    )
    assert [run["id"] for run in _catalog(tmp_path)] == ["batch/seed1"]
    history = _history(directory)
    assert history["rows"] == [[5, 1.2, .5]]
    assert history["checkpoints"] == [5]
    for key in (5, "latest", "best"):
        session = _load(tmp_path, dict(task="walking_x", source=dict(run="batch/seed1", key=key)))
        assert session.definition.environment.physics_substeps == 2
        assert session.definition.environment.gravity == -5
    config = json.loads((directory / "config.json").read_text())
    config.update(verify_top=1, verify_substeps=4, verify_integrator="RK4")
    (directory / "config.json").write_text(json.dumps(config))
    session = _load(tmp_path, dict(task="walking_x", source=dict(run="batch/seed1", key=5)))
    assert session.definition.environment.physics_substeps == 8
    assert session.definition.environment.integrator == "RK4"
    assert task_definition("walking_x").environment.physics_substeps == 1


def test_catalog_champion_and_preview_without_history(tmp_path):
    directory = tmp_path / "group" / "rank01_seed113"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text('{"task":"swimming_target","control_mode":null}')
    best = directory / "best_genotype.json"
    best.write_bytes((GALLERY / "ray.json").read_bytes())
    (directory / "latest_best_genotype.json").symlink_to(best.name)
    metrics = directory / "best_metrics.json"
    metrics.write_text('{"fitness":0.0}')
    run, = _catalog(tmp_path)
    assert run["id"] == "group/rank01_seed113"
    assert (run["mode"], run["fitness"]) == ("graph", 0.0)
    frame = _load(tmp_path, dict(task=run["task"], source=dict(run=run["id"], key="best"))).initial()
    assert _preview(directory) == dict(geometry=frame["geometry"], poses=frame["poses"])

    # Refresh picks up an updated champion even while the metrics are being written.
    best.write_bytes((GALLERY / "racer.json").read_bytes())
    metrics.write_text('{"fitness":')
    updated, = _catalog(tmp_path)
    assert updated["mode"] == "neural" and updated["fitness"] is None
    metrics.write_text('{"fitness":-1.25}')
    assert _catalog(tmp_path)[0]["fitness"] == -1.25


def test_run_paths_are_confined(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    (root / "link").symlink_to(tmp_path, target_is_directory=True)
    (root / "config.json").write_text('{"task":"walking_x"}')
    (root / "best_genotype.json").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="Invalid run path"):
        _preview(root)
    for path in ("../", "link", str(tmp_path), "."):
        with pytest.raises(ValueError, match="Invalid run path"):
            _load(root, dict(task="walking_x", source=dict(run=path, key="best")))


def test_published_swimmers(tmp_path):
    root = GALLERY.parent / "published-runs"
    catalog = json.loads((root / "index.json").read_text())
    assert [(group["id"], group["mode"]) for group in catalog] == [
        ("top10_graph1", "graph"), ("top10_neural", "neural"),
    ]
    expected = {root / "index.json"}
    for group in catalog:
        assert group["task"] == "swimming_target"
        assert [entry["rank"] for entry in group["champions"]] == list(range(1, 11))
        for entry in group["champions"]:
            assert entry["file"] == f"{group['id']}/rank{entry['rank']:02d}_seed{entry['seed']}.json"
            assert 0 <= entry["reached"] <= 1
            path = root / entry["file"]
            expected.add(path)
            genotype = json.loads(path.read_text())
            assert "archived_nodes" not in genotype and "archived_connections" not in genotype
            session = _load(tmp_path, dict(task=group["task"], source=dict(genotype=genotype)))
            frame = session.initial()
            assert frame["mode"] == group["mode"]
            assert entry["preview"] == dict(geometry=frame["geometry"], poses=frame["poses"])
            assert session.advance(1)["time"] > 0
    assert {path for path in root.rglob("*") if path.is_file()} == expected


def test_static_runtime_contains_only_simulation_sources():
    with ZipFile(GALLERY.parent / "runtime.zip") as archive:
        names = archive.namelist()
        assert "evc3d/web_scene.py" in names
        assert "evc3d/web.py" not in names
        for name in names:
            assert name.startswith("evc3d/") and name.endswith(".py")
            assert archive.read(name) == (ROOT / name).read_bytes(), (
                "Refresh the static viewer with python tools/build_web_runtime.py"
            )
