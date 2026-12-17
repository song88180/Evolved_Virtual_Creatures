"""Read-only run catalog and per-connection simulation for evc3d serve."""

import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re

from .cli.args import resolve_task_definition
from .cli.evolve import _config_for_generation, _environment_for_generation, _verification_environment
from .evolution_tasks import task_definition, task_names
from .genes import CONTROL_MODES
from .genotype_io import load_genotype_from_json
from .web_scene import WebScene, _read_upload

_STATIC = Path(__file__).resolve().parents[1] / "docs" / "simulator"


def _inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Invalid run path.")
    return path


def _config(directory):
    config = json.loads(_inside(directory, "config.json").read_text())
    if config["task"] not in task_names():
        raise ValueError("Unsupported task.")
    return config


@lru_cache(maxsize=2048)
def _controller(path, revision):
    # The CLI's control_mode is usually null. Read the saved creature once per
    # revision, without retaining its weights or archived genes in the catalog.
    mode = json.loads(path.read_bytes())["control_mode"]
    return mode if mode in CONTROL_MODES else None


def _fitness(directory):
    try:
        metrics = json.loads(_inside(directory, "best_metrics.json").read_bytes())
        score = metrics["fitness"]
        if type(score) in (int, float) and math.isfinite(score):
            return score
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        # A champion can be saved before its metrics are available.
        pass
    return None


def _catalog(root):
    runs = []
    for path, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "generation_bests"]
        if "config.json" not in files or "best_genotype.json" not in files:
            continue
        directory = Path(path)
        try:
            config = _config(directory)
            updated = _inside(directory, "latest_best_genotype.json").stat().st_mtime
            best = _inside(directory, "best_genotype.json")
            info = best.stat()
            mode = _controller(best, (info.st_mtime_ns, info.st_size))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        runs.append(dict(id=directory.relative_to(root).as_posix(), task=config["task"],
                         mode=mode, fitness=_fitness(directory), updated=updated))
    return sorted(runs, key=lambda r: r["updated"], reverse=True)


def _metrics(directory):
    path = _inside(directory, "metrics.jsonl")
    if not path.is_file():
        return []
    rows = []
    with path.open() as file:
        for line in file:
            try:
                row = json.loads(line)
                values = [row["generation"], row["best_fitness"], row.get("mean_fitness")]
                if (type(values[0]) is int and math.isfinite(values[1])
                        and (values[2] is None or math.isfinite(values[2]))):
                    rows.append(values)
            except (ValueError, TypeError, KeyError):
                # The writer can be in the middle of appending a generation.
                continue
    return rows


def _history(directory):
    config = _config(directory)
    folder = _inside(directory, "generation_bests")
    checkpoints = sorted(
        int(m[1]) for path in folder.glob("generation_*.json")
        if (m := re.fullmatch(r"generation_(\d+).json", path.name))
    )
    return dict(task=config["task"], checkpoints=checkpoints, rows=_metrics(directory),
                updated=_inside(directory, "latest_best_genotype.json").stat().st_mtime_ns)


def _checkpoint(directory, key):
    if key in ("best", "latest"):
        name = "best_genotype.json" if key == "best" else "latest_best_genotype.json"
    elif type(key) is int and key >= 0:
        name = f"generation_bests/generation_{key:04d}.json"
    else:
        raise ValueError("Unknown checkpoint.")
    return load_genotype_from_json(_inside(directory, name))


def _preview(directory):
    # Use a neutral pose without settling, targets or contest opponents.
    scene = WebScene(task_definition("swimming_x"), _checkpoint(directory, "best"))
    return dict(geometry=scene.geometry, poses=scene.advance(0)["poses"])


def _load(root, message):
    task = message["task"]
    if task not in task_names():
        raise ValueError("Unknown task.")
    source = message["source"]
    args = argparse.Namespace(task=task, physics_substeps=4)
    generation = None
    if "run" in source:
        directory = _inside(root, source["run"])
        config = _config(directory)
        key = source["key"]
        genotype = _checkpoint(directory, key)
        if config["task"] == task:
            args = argparse.Namespace(**config)
            # Older chase runs serialized the original 0.75 m default as null.
            if task == "walking_predator_prey" and config.get("start_gap") is None:
                args.start_gap = 0.75
            if type(key) is int:
                generation = key
            elif rows := _metrics(directory):
                generation = (max(rows, key=lambda r: r[1]) if key == "best"
                              and not task_definition(task).is_contest else rows[-1])[0]
    else:
        genotype = _read_upload(source["genotype"])
    definition = resolve_task_definition(args)
    if generation is not None:
        defaults = dict(gradual_gravity_change=None, light_response_schedule=None,
                        target_resample="fixed", seed=0, generations=generation)
        options = argparse.Namespace(**(defaults | vars(args)))
        definition.environment = _environment_for_generation(definition.environment, options, generation)
        definition.config = _config_for_generation(definition.config, options, generation)
    if (not definition.is_contest and getattr(args, "verify_top", 0)
            and hasattr(args, "verify_substeps") and hasattr(args, "verify_integrator")):
        definition.environment = _verification_environment(definition.environment, args)
    other = message.get("opponent")
    opponent = None
    if other and definition.is_contest:
        opponent = (_checkpoint(_inside(root, other["run"]), other["key"])
                    if "run" in other else _read_upload(other["genotype"]))
    elif (definition.rollout_policy.predator_prey and "run" in source
          and config["task"] == task):
        opponent = _checkpoint(_inside(directory, "prey"), key)
    return WebScene(definition, genotype, opponent)


def create_app(runs, host="127.0.0.1"):
    """Create a FastAPI viewer rooted at a user-selected directory of runs."""
    from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.concurrency import run_in_threadpool
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    root = Path(runs).resolve()
    app = FastAPI(openapi_url=None)
    if host != "0.0.0.0" and host != "::":
        allowed = ["localhost", "127.0.0.1"] if host in ("localhost", "127.0.0.1") else [host]
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (_STATIC / "index.html").read_text().replace('data-engine="wasm"', 'data-engine="native"')

    @app.get("/api/runs")
    def runs_list():
        return _catalog(root)

    @app.get("/api/history")
    def history(run: str):
        try:
            return _history(_inside(root, run))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise HTTPException(404, "Run unavailable.") from exc

    @app.get("/api/preview")
    def preview(run: str):
        try:
            directory = _inside(root, run)
            _config(directory)
            return _preview(directory)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise HTTPException(404, "Preview unavailable.") from exc

    @app.websocket("/ws")
    async def simulate(socket: WebSocket):
        if socket.headers.get("origin") != "http://" + socket.headers.get("host", ""):
            await socket.close()
            return
        await socket.accept()
        session = None
        try:
            while True:
                try:
                    message = await socket.receive_json()
                except (ValueError, KeyError):
                    await socket.send_json({"error": "Expected a JSON message."})
                    continue
                try:
                    if message.get("action") == "load":
                        session = None
                        session = await run_in_threadpool(_load, root, message)
                        frame = session.initial()
                    elif session and message.get("action") == "advance":
                        frame = await run_in_threadpool(session.advance, message["steps"],
                                                        message.get("light"), message.get("move"))
                    else:
                        raise ValueError("Load a creature first.")
                except Exception as exc:
                    frame = {"error": "Checkpoint unavailable." if isinstance(exc, OSError)
                             else str(exc)[:300] or "Unable to simulate this genotype."}
                await socket.send_json(frame)
        except WebSocketDisconnect:
            pass

    app.mount("/", StaticFiles(directory=_STATIC))
    return app
