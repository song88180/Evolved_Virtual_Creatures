"""Attach eyes to the root of an existing genotype (e.g. an evolved swimmer).

usage: python experiments/target_seeking/add_eyes.py IN.json OUT.json [--symmetry xz xy]
           [--face +x]

Adds one eye node and one connection from the root's FACE. Each symmetry plane
doubles the eyes (mirrored readings, see evc3d.light): ``xz`` gives a
left/right pair, ``xz xy`` four eyes. The eyes sit off-centre on the face so
mirrored copies are apart. The creature's controller is unchanged, so it
behaves exactly as before until evolution wires the eyes in.
"""

from __future__ import annotations

import argparse

from evc3d.genes import ConnectionGene, NodeGene, orientation_for_parent_face
from evc3d.genotype_io import load_genotype_from_json, save_genotype_to_json


def add_eyes(genotype, symmetry=("xz",), face="+x"):
    name = "eye"
    while name in genotype.nodes or name in genotype.archived_nodes:
        name += "_"
    connection_name = f"{name}_connection"
    while connection_name in genotype.connections or connection_name in genotype.archived_connections:
        connection_name += "_"
    genotype.nodes[name] = NodeGene(
        name, (0.01, 0.01, 0.01), joint_type="fixed", shape="sphere", part="eye"
    )
    genotype.connections[connection_name] = ConnectionGene(
        name=connection_name,
        child=name,
        axis=(0.0, 1.0, 0.0),
        parent_face=face,
        surface_uv=(0.5, 0.5),
        symmetry=tuple(symmetry),
        orientation=orientation_for_parent_face(face),
        motor_enabled=False,
    )
    genotype.nodes[genotype.root].child_connections.append(connection_name)
    genotype.rebuild_node_name_allocator()
    genotype.rebuild_connection_name_allocator()
    return genotype


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--symmetry", nargs="*", default=["xz"])
    parser.add_argument("--face", default="+x")
    args = parser.parse_args()
    genotype = add_eyes(load_genotype_from_json(args.source), args.symmetry, args.face)
    save_genotype_to_json(genotype, args.output)
    print(f"Added {2 ** len(args.symmetry)} eye(s) to {args.source} -> {args.output}")


if __name__ == "__main__":
    main()
