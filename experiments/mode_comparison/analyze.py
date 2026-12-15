"""Collect all runs into a CSV, compute statistics, and write summary.json + figures."""
import json, math
from pathlib import Path
import numpy as np

ROOT = Path("runs/mode_comparison")
OUT = Path("experiments/mode_comparison/results")
OUT.mkdir(parents=True, exist_ok=True)
ARMS = ["neural", "neural_fast", "neural_random", "graph"]
COLORS = {"neural_random": "#1f9d6b", "neural": "#2a6fdb", "neural_fast": "#7fb2ff", "graph": "#e07a1f"}
LABELS = {"neural_random": "neural (random init)", "neural": "neural (osc 1 rad/s)", "neural_fast": "neural (osc 8 rad/s)", "graph": "graph"}
import os
GENS = int(os.environ.get("GENS", 100))
THRESHOLDS = {"walking_x": 0.5, "swimming_x": None}

def load():
    runs = []
    for exp_dir in sorted(ROOT.glob("*/")):
        if not exp_dir.is_dir():
            continue
        for task_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
            for arm_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
                for seed_dir in sorted(arm_dir.glob("seed*")):
                    f = seed_dir / "metrics.jsonl"
                    if not f.exists():
                        continue
                    rows = [json.loads(x) for x in f.open()]
                    if not rows:
                        continue
                    best_ever = [r["best_ever_fitness"] for r in rows]
                    mean = [r["mean_fitness"] for r in rows]
                    last = rows[-1]["best_ever_metrics"] or {}
                    runs.append(dict(
                        exp=exp_dir.name, task=task_dir.name, arm=arm_dir.name,
                        seed=int(seed_dir.name[4:]), gens=len(rows),
                        complete=len(rows) >= GENS, best=best_ever, mean=mean,
                        final=best_ever[-1],
                        bodies=last.get("body_count"), volume=last.get("total_volume"),
                        distance=last.get("forward_distance"),
                        fail_rate=float(np.mean([r["build_failures"] for r in rows])),
                    ))
    return runs

def cell(runs, exp, task, arm, complete_only=True):
    return [r for r in runs if r["exp"] == exp and r["task"] == task and r["arm"] == arm
            and (r["complete"] or not complete_only)]

def summarize(vals):
    v = np.array(vals, float)
    if len(v) == 0:
        return None
    return dict(n=len(v), median=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), mean=float(v.mean()),
                min=float(v.min()), max=float(v.max()))

def mwu(a, b, permutations=100_000):
    """Two-sided permutation test on the rank-sum statistic; also P(a > b) (+ half ties)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = np.concatenate([a, b])
    ranks = stats_rank(pooled)
    n = len(a)
    observed = ranks[:n].sum()
    rng = np.random.default_rng(0)
    idx = np.argsort(rng.random((permutations, len(pooled))), axis=1)[:, :n]
    sums = ranks[idx].sum(1)
    mean = n * (len(pooled) + 1) / 2
    p = float((np.abs(sums - mean) >= abs(observed - mean) - 1e-9).mean())
    gt = (a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()
    return dict(p=p, p_superiority=float(gt / (len(a) * len(b))))

def stats_rank(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x)); ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):  # average ranks for ties
        m = x == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks

def gens_to(r, thr):
    for i, v in enumerate(r["best"]):
        if v >= thr:
            return i
    return None

def main():
    runs = load()
    summary = dict(cells={}, tests={}, speed={}, progress={})
    with (OUT / "runs.csv").open("w") as f:
        f.write("exp,task,arm,seed,generations,complete,final_fitness,bodies,total_volume,forward_distance,mean_build_failures\n")
        for r in runs:
            f.write(",".join(str(x) for x in (r["exp"], r["task"], r["arm"], r["seed"], r["gens"], r["complete"],
                     r["final"], r["bodies"], r["volume"], r["distance"], round(r["fail_rate"], 2))) + "\n")
    combos = sorted({(r["exp"], r["task"]) for r in runs})
    for exp, task in combos:
        key = f"{exp}/{task}"
        summary["cells"][key] = {}
        finals = {}
        for arm in ARMS:
            rs = cell(runs, exp, task, arm)
            partial = cell(runs, exp, task, arm, complete_only=False)
            summary["progress"][f"{key}/{arm}"] = dict(complete=len(rs), started=len(partial))
            if rs:
                finals[arm] = [r["final"] for r in rs]
                s = summarize(finals[arm]); s["bodies_median"] = float(np.median([r["bodies"] for r in rs if r["bodies"]]))
                summary["cells"][key][arm] = s
                thr = THRESHOLDS.get(task)
                if thr is not None:
                    g = [gens_to(r, thr) for r in rs]
                    summary["speed"][f"{key}/{arm}"] = dict(
                        threshold=thr, reached=sum(x is not None for x in g), n=len(g),
                        median_gen=(float(np.median([x for x in g if x is not None])) if any(x is not None for x in g) else None))
        summary.setdefault("curves", {})[key] = {}
        summary.setdefault("finals", {})[key] = {}
        for arm in ARMS:
            rs = cell(runs, exp, task, arm)
            if rs:
                m = np.array([r["best"][:GENS] for r in rs])
                summary["curves"][key][arm] = dict(
                    median=np.median(m, 0).tolist(), q1=np.percentile(m, 25, 0).tolist(),
                    q3=np.percentile(m, 75, 0).tolist())
                summary["finals"][key][arm] = [r["final"] for r in rs]
        for a, b in (("graph", "neural"), ("graph", "neural_fast"), ("graph", "neural_random"), ("neural_fast", "neural"), ("neural_random", "neural")):
            if a in finals and b in finals:
                t = mwu(finals[a], finals[b])
                if t:
                    # seeds are paired by index (same RNG seed) but trajectories diverge, so unpaired test is primary
                    summary["tests"][f"{key}: {a} vs {b}"] = t
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["cells"], indent=1)[:1500]); print(summary["progress"])

if __name__ == "__main__":
    main()
