"""Summarise the neural weight mutation-size experiment (fixed body, walking_x).

Compares the new arms with the existing fixed-body baselines (std 0.05) and graph.
"""
import importlib.util, json, os
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("nf", "experiments/neural_features/analyze.py")
nf = importlib.util.module_from_spec(spec); spec.loader.exec_module(nf)
mc = nf.mc
OUT = Path("experiments/neural_features/results"); OUT.mkdir(parents=True, exist_ok=True)
NEWARMS = ["mut0.2", "mut0.5", "mut1.0", "mut0.5_rate"]
REF = {"neural_fast": ("fixedbody", "neural_fast"), "neural_random": ("fixedbody", "neural_random"), "graph": ("fixedbody", "graph")}

def runs_for(root, exp, arm):
    return [r for r in nf.read_runs(root, exp_filter={exp}, arm_filter={arm})
            if r["task"] == "walking_x" and r["complete"]]

def main():
    groups = {}
    for arm in NEWARMS:
        groups[arm] = [r for r in nf.read_runs("runs/neural_features", exp_filter={"mutsize"}, arm_filter={arm}) if r["complete"]]
    for name, (exp, arm) in REF.items():
        groups[name] = runs_for("runs/neural_features", exp, arm)
    summary = dict(cells={}, curves={}, finals={}, speed={}, tests={}, energy={})
    for name, rs in groups.items():
        if not rs:
            continue
        f = [r["final"] for r in rs]
        summary["cells"][name] = mc.summarize(f)
        summary["finals"][name] = f
        m = np.array([r["best"][:nf.GENS] for r in rs])
        summary["curves"][name] = dict(median=np.median(m, 0).tolist(), q1=np.percentile(m, 25, 0).tolist(), q3=np.percentile(m, 75, 0).tolist())
        g = [mc.gens_to(r, 0.5) for r in rs]
        summary["speed"][name] = dict(reached=sum(x is not None for x in g), n=len(g),
            median_gen=(float(np.median([x for x in g if x is not None])) if any(x is not None for x in g) else None),
            above_0_05=sum(x > 0.05 for x in f), above_0_3=sum(x > 0.3 for x in f))
        e = []
        for r in rs:
            exp = "mutsize" if name in NEWARMS else "fixedbody"
            arm = name
            p = Path("runs/neural_features") / exp / "walking_x" / arm / f"seed{r['seed']}" / "best_metrics.json"
            if p.exists():
                e.append(json.load(open(p)).get("control_energy"))
        e = [x for x in e if x is not None]
        summary["energy"][name] = float(np.median(e)) if e else None
    pairs = [(a, "neural_fast") for a in NEWARMS] + [(a, "graph") for a in NEWARMS] + [("mut0.5_rate", "mut0.5")]
    for a, b in pairs:
        if a in summary["finals"] and b in summary["finals"]:
            t = mc.mwu(summary["finals"][a], summary["finals"][b])
            if t:
                summary["tests"][f"{a} vs {b}"] = t
    (OUT / "mutation_size_summary.json").write_text(json.dumps(summary, indent=2))
    for k, c in summary["cells"].items():
        print("%-14s n=%d median %.3f IQR %.3f..%.3f max %.3f  >0.05: %d  >0.3: %d  reached0.5: %d  energy %s" % (
            k, c["n"], c["median"], c["q1"], c["q3"], c["max"], summary["speed"][k]["above_0_05"], summary["speed"][k]["above_0_3"],
            summary["speed"][k]["reached"], summary["energy"][k] and round(summary["energy"][k])))
    for k, v in summary["tests"].items():
        print(k, "p=%.4f" % v["p"], "P=%.2f" % v["p_superiority"])

if __name__ == "__main__":
    main()
