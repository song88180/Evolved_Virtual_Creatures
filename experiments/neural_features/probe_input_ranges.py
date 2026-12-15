"""Measure the neural-input ranges that evolved creatures actually see.

Replays the best genotype of each earlier neural run and records the observation
the controllers receive, so the 'norm' feature scales can be chosen from data.
"""
import glob, json, sys
import numpy as np
import evc3d.control as control
from evc3d.evaluation import evaluate_task
from evc3d.evolution_tasks import task_definition
from evc3d.genotype_io import load_genotype_from_json

GROUPS = {"joint_vel": [2], "up": [3, 4, 5], "root_lin_vel": [6, 7, 8], "root_ang_vel": [9, 10, 11]}
rows, contact_frac = [], []
orig_obs, orig_floor = control._neural_observation, control._floor_contact_bodies
touch = {"n": 0, "touching": 0}

def spy_obs(model, data, controller, contact_bodies, state):
    obs = orig_obs(model, data, controller, contact_bodies, state)
    if controller.joint_type != "ball":
        rows.append(obs[:13])
    return obs

def spy_floor(model, data):
    bodies = orig_floor(model, data)
    touch["n"] += 1; touch["touching"] += bool(bodies)
    return bodies

control._neural_observation = spy_obs
control._floor_contact_bodies = spy_floor
out = {}
for task in ("walking_x", "swimming_x"):
    rows.clear()
    for path in sorted(glob.glob(f"runs/mode_comparison/main/{task}/neural/seed*/best_genotype.json")):
        g = load_genotype_from_json(path)
        evaluate_task(g, task_definition(task))
    obs = np.array(rows)
    res = {}
    for name, cols in GROUPS.items():
        v = np.abs(obs[:, cols]).ravel()
        res[name] = {f"p{q}": float(np.percentile(v, q)) for q in (50, 90, 99)} | {"max": float(v.max())}
    out[task] = {"samples": len(rows), "abs_percentiles": res}
# floor contact check on a short walking replay with the contact feature switched on
from evc3d.genotype_io import configure_neural
g = configure_neural(load_genotype_from_json("examples/example_genotype.json"), ("contact",), 4)
from evc3d.evolution_tasks.walking_x import WalkingEvaluationConfig
evaluate_task(g, task_definition("walking_x"), WalkingEvaluationConfig(episode_seconds=3.0))
out["walking_contact_steps"] = dict(touch)
print(json.dumps(out, indent=1))
json.dump(out, open("experiments/neural_features/input_ranges.json", "w"), indent=1)
