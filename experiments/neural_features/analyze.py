"""Collect the neural-feature ablation into results/summary.json and runs.csv.

New arms come from runs/neural_features. For the evolving-body cells the baselines
(neural, neural_fast, graph) are the runs from the earlier mode comparison, which
used the same seed body, settings and seeds 0-9.
"""
import importlib.util, json, os
from pathlib import Path
import numpy as np
from evc3d.controller_spec import NeuralSpec

spec = importlib.util.spec_from_file_location("mc", "experiments/mode_comparison/analyze.py")
mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)

OUT = Path("experiments/neural_features/results"); OUT.mkdir(parents=True, exist_ok=True)
GENS = int(os.environ.get("GENS", 100))
NEW = ["A_inputs", "B_state", "AB", "A_contact", "ABC"]
DIAG = ["neural_random", "A_inputs_random"]
ARMS = ["neural", "neural_fast", *NEW, *DIAG, "graph"]
BASELINES_MAIN = {"neural", "neural_fast", "graph"}
FEATURES = {
    "A_inputs": (("cos", "norm", "local", "parent_angle"), 16),
    "B_state": (("prev_output", "recurrent"), 16),
    "AB": (("cos", "norm", "local", "parent_angle", "prev_output", "recurrent"), 16),
    "A_contact": (("cos", "norm", "local", "parent_angle", "contact"), 16),
    "ABC": (("cos", "norm", "local", "parent_angle", "prev_output", "recurrent", "smooth"), 8),
    "neural": ((), 16), "neural_fast": ((), 16), "neural_random": ((), 16),
    "A_inputs_random": (("cos", "norm", "local", "parent_angle"), 16),
}

def read_runs(root, exp_filter=None, arm_filter=None):
    runs = []
    for exp_dir in sorted(Path(root).glob("*/")):
        if not exp_dir.is_dir() or (exp_filter and exp_dir.name not in exp_filter):
            continue
        for task_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
            for arm_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
                if arm_filter and arm_dir.name not in arm_filter:
                    continue
                for seed_dir in sorted(arm_dir.glob("seed*")):
                    f = seed_dir / "metrics.jsonl"
                    if not f.exists():
                        continue
                    rows = [json.loads(x) for x in f.open()]
                    if not rows:
                        continue
                    best = [r["best_ever_fitness"] for r in rows]
                    last = rows[-1]["best_ever_metrics"] or {}
                    runs.append(dict(exp=exp_dir.name, task=task_dir.name, arm=arm_dir.name,
                        seed=int(seed_dir.name[4:]), gens=len(rows), complete=len(rows) >= GENS,
                        best=best, final=best[-1], bodies=last.get("body_count"),
                        first_ok=next((i for i, v in enumerate(best) if v > -1), None)))
    return runs

def params_per_hinge(arm):
    if arm == "graph":
        return None
    features, hidden = FEATURES[arm]
    s = NeuralSpec(features, hidden)
    return hidden * s.input_dim("hinge") + hidden + hidden + 1

def cell(runs, exp, task, arm):
    return [r for r in runs if (r["exp"], r["task"], r["arm"]) == (exp, task, arm) and r["complete"]]

def main():
    runs = read_runs("runs/neural_features") + read_runs(
        "runs/mode_comparison", exp_filter={"main"}, arm_filter=BASELINES_MAIN)
    with (OUT / "runs.csv").open("w") as f:
        f.write("exp,task,arm,seed,generations,complete,final_fitness,bodies,first_viable_generation\n")
        for r in runs:
            f.write(",".join(map(str, (r["exp"], r["task"], r["arm"], r["seed"], r["gens"], r["complete"],
                                       r["final"], r["bodies"], r["first_ok"]))) + "\n")
    summary = dict(cells={}, curves={}, finals={}, tests={}, speed={}, progress={}, params={a: params_per_hinge(a) for a in ARMS})
    for exp, task in sorted({(r["exp"], r["task"]) for r in runs}):
        key = f"{exp}/{task}"
        summary["cells"][key] = {}; summary["curves"][key] = {}; summary["finals"][key] = {}
        finals = {}
        for arm in ARMS:
            rs = cell(runs, exp, task, arm)
            summary["progress"][f"{key}/{arm}"] = dict(complete=len(rs), started=len([r for r in runs if (r["exp"], r["task"], r["arm"]) == (exp, task, arm)]))
            if not rs:
                continue
            finals[arm] = [r["final"] for r in rs]
            c = mc.summarize(finals[arm])
            c["bodies_median"] = float(np.median([r["bodies"] for r in rs if r["bodies"]]))
            fo = [r["first_ok"] for r in rs if r["first_ok"] is not None]
            c["first_viable_median"] = float(np.median(fo)) if fo else None
            summary["cells"][key][arm] = c
            m = np.array([r["best"][:GENS] for r in rs])
            summary["curves"][key][arm] = dict(median=np.median(m, 0).tolist(), q1=np.percentile(m, 25, 0).tolist(), q3=np.percentile(m, 75, 0).tolist())
            summary["finals"][key][arm] = finals[arm]
            if task == "walking_x":
                g = [mc.gens_to(r, 0.5) for r in rs]
                summary["speed"][f"{key}/{arm}"] = dict(threshold=0.5, reached=sum(x is not None for x in g), n=len(g),
                    median_gen=(float(np.median([x for x in g if x is not None])) if any(x is not None for x in g) else None))
        pairs = [(a, "neural_fast") for a in NEW] + [(a, "graph") for a in NEW] + [
            ("neural_fast", "graph"), ("A_contact", "A_inputs"), ("AB", "A_inputs"), ("AB", "B_state"), ("ABC", "AB"),
            ("neural_random", "neural_fast"), ("neural_random", "graph"), ("A_inputs_random", "neural_random"), ("A_inputs_random", "graph")]
        for a, b in pairs:
            if a in finals and b in finals:
                t = mc.mwu(finals[a], finals[b])
                if t:
                    summary["tests"][f"{key}: {a} vs {b}"] = t
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary["cells"].items():
        for a, c in v.items():
            print(k, a, c["n"], round(c["median"], 3), round(c["q1"], 3), round(c["q3"], 3))

if __name__ == "__main__":
    main()
