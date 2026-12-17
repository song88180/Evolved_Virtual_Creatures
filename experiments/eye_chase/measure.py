"""Audit eyes and replay unseen chases with and without the focal animal's vision."""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean

import mujoco
import numpy as np

from evc3d.brain_functions import NEURON_ARITY
from evc3d.evolution_tasks import task_definition
from evc3d.genotype_io import load_genotype_from_json
from evc3d.match import build_match, MatchBuildFailure
from evc3d.phenotype import PhenotypeBuilder

TASK = task_definition("walking_predator_prey")
ROLES = ("predator", "prey")
# Held-out combinations of surface gap, placement seed and reference heading.
CASES = [(0.35, 41, 0), (0.55, 82, 18), (0.9, 74, -18), (1.15, 19, 0)]


def audit(path):
    builder = PhenotypeBuilder(load_genotype_from_json(path), TASK)
    builder.build()
    spec = builder.brain_spec
    n = len(spec.neurons)
    light = {n+i for i, sensor in enumerate(spec.sensors) if sensor.kind == "light"}
    stack = [e.slot for e in spec.effectors if e.weight]
    seen = set()
    while stack:
        i = stack.pop()
        if i < 0 or i in seen:
            continue
        seen.add(i)
        if i < n:
            neuron = spec.neurons[i]
            stack.extend(j for j, w in neuron.inputs[:NEURON_ARITY[neuron.function]] if w)
    return len(builder.eyes), int(bool(light & seen)), len(spec.effectors)


def turn_reference(match, side, angle):
    """Turn the reference walker around its vertical root axis after settling."""
    c = match.contestants[side]
    ids = c.qpos_ids[3:7]
    half = math.radians(angle) / 2
    rot = np.array([math.cos(half), 0., 0., math.sin(half)])
    result = np.empty(4)
    mujoco.mju_mulQuat(result, rot, match.data.qpos[ids])
    match.data.qpos[ids] = result
    mujoco.mj_forward(match.model, match.data)
    c.start_center_of_mass = c.center_of_mass(match.model, match.data)


def play(job):
    path, role, reverse, case, muted, opponent, substeps = job
    gap, seed, yaw = case
    definition = replace(
        TASK, config=replace(TASK.config, start_gap=gap, pairing_seed=seed, episode_seconds=5.0),
        environment=replace(TASK.environment, physics_substeps=substeps),
    )
    # A common clock-driven walker heading away from the predator. Its eye
    # input is always muted, keeping its pre-contact path independent of us.
    focal_genotype = load_genotype_from_json(path)
    rival = load_genotype_from_json(opponent or "examples/chaser_eye_graph.json")
    side = ROLES.index(role) ^ reverse
    pair = (rival, focal_genotype) if side else (focal_genotype, rival)
    try:
        match = build_match(pair, definition)
    except MatchBuildFailure as error:
        return dict(error=str(error))
    failures = match.start()
    if failures:
        return dict(error=str(failures))
    if opponent is None:
        turn_reference(match, 1-side, yaw + 180 * reverse)
        match.contestants[1-side].brain.opponent_root_id = None
    focal = match.contestants[side]
    if muted and focal.brain is not None:
        focal.brain.opponent_root_id = None
    outcome = match.run()
    if outcome.failures:
        return dict(error=str(outcome.failures))
    own = outcome.metrics[side]
    sign = 1 - 2 * reverse
    return dict(error="", gain=sign * own["mean_distance_gain"],
                travel=sign * own["forward_distance"], separation=own["mean_separation"],
                contact=own["contact_seconds"], effort=own["control_energy"],
                caught=int(own["contact_seconds"] > 0))


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def measure(directory, pool, generation, partner, substeps):
    summaries = []
    trials = []
    roots = [directory, directory / "prey"]
    if generation == -1:
        config = json.loads((directory / "config.json").read_text())
        paths = [Path(config["genotype"]), Path(config["prey_genotype"] or config["genotype"])]
    else:
        paths = [root / "generation_bests" / f"generation_{generation:04}.json" for root in roots]
    cases = [(gap, seed, 0) for gap, seed, _ in CASES] if partner else CASES
    for i, (role, path) in enumerate(zip(ROLES, paths)):
        if not path.exists():
            raise ValueError(f"Missing checkpoint {path}")
        eyes, wired, motors = audit(path)
        recent = [audit(path.with_name(f"generation_{g:04}.json"))
                  for g in range(max(0, generation-49), generation+1)]
        opponent = paths[1-i] if partner else None
        jobs = list(product([path], [role], [0, 1], cases, [0, 1], [opponent], [substeps]))
        results = list(pool.map(play, jobs))
        for (_, _, reverse, (gap, seed, yaw), muted, _, _), row in zip(jobs, results):
            trials.append(dict(role=role, reverse=reverse, gap=gap, seed=seed, yaw=yaw,
                               muted=muted, **row))
        pairs = list(zip(results[::2], results[1::2]))
        valid = [(a, b) for a, b in pairs if not a["error"] and not b["error"]]
        summary = dict(run=directory.name, generation=generation, role=role,
                       opponent="partner" if partner else "reference",
                       eyes=eyes, wired=wired, motors=motors, recent=len(recent),
                       recent_eyes=sum(e > 0 for e, _, _ in recent),
                       recent_wired=sum(w for _, w, _ in recent), pairs=len(valid))
        for j, prefix in enumerate(("", "muted_")):
            if valid:
                for key in ("gain", "travel", "separation", "contact", "effort", "caught"):
                    summary[prefix + key] = round(mean(pair[j][key] for pair in valid), 5)
        summary["substeps"] = substeps
        for start, label in enumerate(("forward", "reverse")):
            block = pairs[start * len(cases):(start+1) * len(cases)]
            # Positive means closer for a predator or farther away for a prey.
            effects = [(1-2*i) * (b["separation"] - a["separation"])
                       for a, b in block if not a["error"] and not b["error"]]
            summary[f"initial_{label}_benefit_m"] = round(mean(effects), 4) if effects else None
        summaries.append(summary)
        print(directory.name, role, {k: v for k, v in summary.items() if k in (
            "eyes", "wired", "recent_wired", "pairs", "gain", "muted_gain", "contact",
            "muted_contact", "separation", "muted_separation")}, flush=True)
    suffix = f"{generation}_partner" if partner else str(generation)
    if substeps != 4:
        suffix += f"_substeps{substeps}"
    write(directory / f"chases_{suffix}.csv", trials)
    write(directory / f"summary_{suffix}.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--generation", type=int, default=300, help="Use -1 for unmutated seeds.")
    parser.add_argument("--partner", action="store_true", help="Face the coevolved opponent.")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for run in args.runs:
            measure(run, pool, args.generation, args.partner, args.substeps)
