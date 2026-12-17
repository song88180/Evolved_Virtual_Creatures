"""Export only the ranked swimming champions selected for Creature Lab."""

import json
from pathlib import Path
import re

from evc3d.web import _preview


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "docs" / "simulator" / "published-runs"
# Only export the collections selected for publication.
COLLECTIONS = {"top10_graph1": "graph", "top10_neural": "neural"}


def export(runs, destination):
    catalog = []
    files = {}
    for name, mode in COLLECTIONS.items():
        champions = []
        for directory in sorted((runs / name).iterdir()):
            match = re.fullmatch(r"rank(\d+)_seed(\d+)", directory.name)
            if not match:
                continue
            rank, seed = map(int, match.groups())
            genotype = json.loads((directory / "best_genotype.json").read_text())
            if genotype["control_mode"] != mode:
                raise ValueError(f"Unexpected controller in {directory}")
            genotype.pop("archived_nodes", None)
            genotype.pop("archived_connections", None)
            path = f"{name}/{directory.name}.json"
            files[path] = json.dumps(genotype, separators=(",", ":"), allow_nan=False)
            metrics = json.loads((directory / "best_metrics.json").read_text())
            champions.append(dict(rank=rank, seed=seed, file=path, fitness=metrics["fitness"],
                                  reached=metrics["target_reached_fraction"],
                                  preview=_preview(directory)))
        champions.sort(key=lambda item: item["rank"])
        if [item["rank"] for item in champions] != list(range(1, 11)):
            raise ValueError(f"Expected one champion for each rank 1–10 in {name}")
        catalog.append(dict(id=name, mode=mode, task="swimming_target", champions=champions))

    files["index.json"] = json.dumps(catalog, separators=(",", ":"), allow_nan=False)
    for path, content in files.items():
        output = destination / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content + "\n")


if __name__ == "__main__":
    export(ROOT / "runs", DESTINATION)
