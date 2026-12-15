"""Write the three seed genotypes (same body, motionless controllers) for the comparison."""
from pathlib import Path
from evc3d.genotype_io import convert_control_mode, load_genotype_from_json, save_genotype_to_json

out = Path(__file__).parent / "seeds"
out.mkdir(exist_ok=True)
base = load_genotype_from_json("examples/example_genotype.json")
zero_neural = convert_control_mode(convert_control_mode(base, "sine"), "neural")
save_genotype_to_json(zero_neural, out / "neural.json")           # global_control_freq = 1.0
fast = convert_control_mode(zero_neural, "neural")
fast.global_control_freq = 8.0
save_genotype_to_json(fast, out / "neural_fast.json")              # oscillator parity with graph
save_genotype_to_json(convert_control_mode(zero_neural, "graph"), out / "graph.json")

# neural_random: same body, first-layer/second-layer weights drawn like new connections (per-seed draw)
import random
from evc3d.controller_spec import NEURAL_INPUT_DIMS
for seed in range(10):
    g = convert_control_mode(zero_neural, "neural")
    rng = random.Random(1000 + seed)
    for conn in g.connections.values():
        jt = g._connection_child_joint_type(conn)
        if jt in NEURAL_INPUT_DIMS:
            g._initialize_connection_neural_parameters(conn, jt, rng)
    save_genotype_to_json(g, out / f"neural_random_{seed}.json")
