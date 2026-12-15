"""Feature ablation at neural step 1.0, and graph step tuning (fixed body + evolving body).

Writes results/step_summary.json. Held-out selection: each controller's best step is
chosen on seeds 0-4 and reported on seeds 5-9, so the final comparison does not reuse
the runs that picked the step.
"""
import importlib.util, json
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("nf", "experiments/neural_features/analyze.py")
nf = importlib.util.module_from_spec(spec); spec.loader.exec_module(nf)
mc = nf.mc
OUT = Path("experiments/neural_features/results"); OUT.mkdir(parents=True, exist_ok=True)
FEATURE_ARMS = ["A_inputs", "B_state", "AB", "A_contact", "ABC"]
NF = "runs/neural_features"

def get(root, exp, arm):
    return [r for r in nf.read_runs(root, exp_filter={exp}, arm_filter={arm})
            if r["task"] == "walking_x" and r["complete"]]

def sources(cell):
    """arm label -> runs. 'neural@S' / 'graph@S' are the step-size series."""
    s = {}
    if cell == "fixedbody":
        s["neural@0.05"] = get(NF, "fixedbody", "neural_fast")
        for step, arm in (("0.2", "mut0.2"), ("0.5", "mut0.5"), ("1.0", "mut1.0")):
            s[f"neural@{step}"] = get(NF, "mutsize", arm)
        s["graph@0.05"] = get(NF, "fixedbody", "graph")
        for arm in FEATURE_ARMS:
            s[arm] = get(NF + "/step", "fixedbody", arm)
    else:
        s["neural@0.05"] = get("runs/mode_comparison", "main", "neural_fast")
        s["neural@1.0"] = get(NF + "/step", "main", "neural_fast")
        s["graph@0.05"] = get("runs/mode_comparison", "main", "graph")
        for arm in FEATURE_ARMS:
            s[arm] = get(NF + "/step", "main", arm)
    for step in ("0.2", "0.5", "1.0"):
        s[f"graph@{step}"] = get(NF + "/graphstep", cell, f"gstd{step}")
    return {k: v for k, v in s.items() if v}

def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i]); adj[i] = min(1.0, running)
    return adj.tolist()

def med(rs, lo=0, hi=10):
    v = [r["final"] for r in rs if lo <= r["seed"] < hi]
    return float(np.median(v)) if v else None

def main():
    summary = dict(cells={}, curves={}, finals={}, speed={}, tests={}, heldout={}, steps={})
    for cell in ("fixedbody", "main"):
        src = sources(cell); key = f"{cell}/walking_x"
        summary["cells"][key] = {}; summary["curves"][key] = {}; summary["finals"][key] = {}
        for arm, rs in src.items():
            f = [r["final"] for r in rs]
            c = mc.summarize(f); c["bodies_median"] = float(np.median([r["bodies"] for r in rs if r["bodies"]]))
            c["above_0_3"] = int(sum(x > 0.3 for x in f))
            summary["cells"][key][arm] = c; summary["finals"][key][arm] = f
            m = np.array([r["best"][:nf.GENS] for r in rs])
            summary["curves"][key][arm] = dict(median=np.median(m, 0).tolist(), q1=np.percentile(m, 25, 0).tolist(), q3=np.percentile(m, 75, 0).tolist())
            g = [mc.gens_to(r, 0.5) for r in rs]
            summary["speed"][f"{key}/{arm}"] = dict(reached=sum(x is not None for x in g), n=len(g),
                median_gen=(float(np.median([x for x in g if x is not None])) if any(x is not None for x in g) else None))
        base = "neural@1.0"
        # feature arms vs the plain network at step 1.0 (Holm-adjusted within the family)
        fam = [a for a in FEATURE_ARMS if a in src and base in src]
        if fam:
            tests = [mc.mwu([r["final"] for r in src[a]], [r["final"] for r in src[base]]) for a in fam]
            adj = holm([t["p"] for t in tests])
            for a, t, p_adj in zip(fam, tests, adj):
                summary["tests"][f"{key}: {a} vs {base}"] = dict(t, p_holm=p_adj)
        extra = [("AB", "A_inputs"), ("AB", "B_state"), ("ABC", "AB"), ("A_contact", "A_inputs")]
        for a, b in extra:
            if a in src and b in src:
                summary["tests"][f"{key}: {a} vs {b}"] = mc.mwu([r["final"] for r in src[a]], [r["final"] for r in src[b]])
        for gs in ("0.2", "0.5", "1.0"):
            if f"graph@{gs}" in src and "graph@0.05" in src:
                summary["tests"][f"{key}: graph@{gs} vs graph@0.05"] = mc.mwu([r["final"] for r in src[f"graph@{gs}"]], [r["final"] for r in src["graph@0.05"]])
        # held-out step selection
        picks = {}
        for kind in ("neural", "graph"):
            series = {k.split("@")[1]: v for k, v in src.items() if k.startswith(kind + "@")}
            if len(series) < 2:
                continue
            scores = {s: med(rs, 0, 5) for s, rs in series.items()}
            best = max(scores, key=scores.get)
            held = [r["final"] for r in series[best] if r["seed"] >= 5]
            picks[kind] = dict(best_step=best, select_scores=scores, heldout=held,
                               heldout_median=float(np.median(held)) if held else None)
        if "neural" in picks and "graph" in picks:
            t = mc.mwu(picks["neural"]["heldout"], picks["graph"]["heldout"])
            picks["test"] = t
        summary["heldout"][key] = picks
    (OUT / "step_summary.json").write_text(json.dumps(summary, indent=2))
    for key, cells in summary["cells"].items():
        print(key)
        for arm, c in cells.items():
            print("  %-14s n=%2d median %.3f IQR %.3f..%.3f max %.3f >0.3:%d" % (arm, c["n"], c["median"], c["q1"], c["q3"], c["max"], c["above_0_3"]))
    for k, v in summary["tests"].items():
        print(k, "p=%.4f" % v["p"], ("holm=%.4f" % v["p_holm"]) if "p_holm" in v else "", "P=%.2f" % v["p_superiority"])
    for k, v in summary["heldout"].items():
        print(k, {kk: (vv["best_step"], vv["heldout_median"]) if isinstance(vv, dict) and "best_step" in vv else vv for kk, vv in v.items()})

if __name__ == "__main__":
    main()
