"""Seed genotypes for the neural-feature ablation (same bodies, motionless controllers).

Evolving-body arms start from examples/example_genotype.json, like the earlier
mode comparison. Fixed-body arms start from a 7-body chain with thicker limbs
that settles under the verification physics (the example body does not).
"""
import copy, json
from pathlib import Path
from evc3d.genotype_io import (
    configure_neural, convert_control_mode, load_genotype_from_json, save_genotype_to_json,
)

OSC = 8.0  # rad/s, the better of the two baselines in the mode comparison
ARMS = {
    # name: (features, hidden size)
    "A_inputs": (("cos", "norm", "local", "parent_angle"), 16),
    "B_state": (("prev_output", "recurrent"), 16),
    "AB": (("cos", "norm", "local", "parent_angle", "prev_output", "recurrent"), 16),
    "A_contact": (("cos", "norm", "local", "parent_angle", "contact"), 16),
    "ABC": (("cos", "norm", "local", "parent_angle", "prev_output", "recurrent", "smooth"), 8),
}
here = Path(__file__).parent
out = here / "seeds"; out.mkdir(exist_ok=True)

def zero_neural(genotype):
    return convert_control_mode(convert_control_mode(genotype, "sine"), "neural")

def write_family(prefix, base):
    zero = zero_neural(base)
    zero.global_control_freq = OSC
    save_genotype_to_json(zero, out / f"{prefix}neural_fast.json")  # baseline (osc 8)
    graph = convert_control_mode(zero_neural(base), "graph")
    save_genotype_to_json(graph, out / f"{prefix}graph.json")
    for name, (features, hidden) in ARMS.items():
        save_genotype_to_json(configure_neural(zero, features, hidden), out / f"{prefix}{name}.json")

write_family("", load_genotype_from_json("examples/example_genotype.json"))

fixed = json.load(open("examples/example_genotype.json"))
fixed["nodes"]["segment"]["recursive_limit"] = 2
fixed["nodes"]["limb"]["size"] = [0.06, 0.08, 0.05]
fixed_path = out / "fixed_body_source.json"
json.dump(fixed, open(fixed_path, "w"), indent=2)
write_family("fixed_", load_genotype_from_json(fixed_path))
print(sorted(p.name for p in out.glob("*.json")))

# Fixed-body diagnostic: the same networks, but with Gaussian-random starting weights
# (as connections created by topology mutation get), one draw per seed.
import random
from evc3d.controller_spec import NEURAL_INPUT_DIMS
fixed_body = load_genotype_from_json(fixed_path)
zero = zero_neural(fixed_body); zero.global_control_freq = OSC
for name, (features, hidden) in {"neural_random": ((), 16), "A_inputs_random": (ARMS["A_inputs"][0], 16)}.items():
    for seed in range(10):
        g = configure_neural(zero, features, hidden)
        rng = random.Random(2000 + seed)
        for conn in g.connections.values():
            jt = g._connection_child_joint_type(conn)
            if jt in NEURAL_INPUT_DIMS:
                g._initialize_connection_neural_parameters(conn, jt, rng)
        save_genotype_to_json(g, out / f"fixed_{name}_{seed}.json")
