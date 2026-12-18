from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence
import warnings

from .brain_genes import BrainGene
from .controller_spec import (
    BALL_NEURAL_AXES,
    NEURAL_INPUT_DIMS,
    NeuralSpec,
    pad_legacy_neural_w1,
    zero_neural_parameters,
)
from .genes import (
    CONTROL_MODES,
    MAX_BODY_SIZE,
    MIN_BODY_SIZE,
    ConnectionGene,
    NodeGene,
    orientation_for_parent_face,
)
from .genotype import Genotype


GeneSpec = Mapping[str, Mapping[str, Any]]

# Values given to inactive or newly activated sine fields on conversion, so a
# converted creature starts motionless.
INERT_SINE_CONTROL = {
    "control_amp": 0.0,
    "control_freq": 10,
    "control_phase": 0.0,
    "control_phase_depth_scale": 0.0,
    "control_phase_order_scale": 0.0,
}
INERT_GLOBAL_CONTROL_FREQ = 1.0
NEURAL_FIELDS = (
    "neural_w1",
    "neural_b1",
    "neural_w2",
    "neural_b2",
    "neural_output_axes",
    "neural_eye_w1",
)


def build_genotype(
    root: str,
    nodes: GeneSpec | None = None,
    connections: GeneSpec | None = None,
    global_control_freq: float = 1.0,
    control_mode: str = "neural",
    *,
    spec: GeneSpec | None = None,
    neural_features: Sequence[str] = (),
    neural_hidden_size: int = 16,
) -> Genotype:
    """Build a genotype from normalized node and connection specifications."""
    if (
        spec is None
        and nodes is not None
        and connections is None
        and any("children" in node_spec for node_spec in nodes.values())
    ):
        spec = nodes
        nodes = None
    if spec is not None:
        if nodes is not None:
            raise ValueError("Use nodes/connections or spec, not both")
        normalized_nodes: Dict[str, Dict[str, Any]] = {}
        normalized_connections: Dict[str, Dict[str, Any]] = {}
        referenced_children = {
            child["child"]
            for node_spec in spec.values()
            for child in node_spec.get("children", [])
        }
        for node_name, node_spec in spec.items():
            node_data = {key: value for key, value in node_spec.items() if key != "children"}
            child_names = []
            for index, connection in enumerate(node_spec.get("children", []), 1):
                base = f"{node_name}_connection"
                name = base if index == 1 else f"{base}_{index}"
                normalized_connections[name] = dict(connection)
                child_names.append(name)
            if child_names:
                node_data["child_connections"] = child_names
            if node_name != root and node_name in referenced_children:
                node_data.setdefault("joint_type", "fixed")
            normalized_nodes[node_name] = node_data
        nodes = normalized_nodes
        connections = normalized_connections
    if nodes is None:
        raise TypeError("build_genotype requires nodes and connections")
    connections = connections or {}
    node_genes = {
        name: NodeGene(name=name, **dict(spec))
        for name, spec in nodes.items()
    }
    if root not in node_genes:
        raise KeyError(f"Unknown genotype root: {root}")

    connection_genes: Dict[str, ConnectionGene] = {}
    for name, spec in connections.items():
        child = spec.get("child")
        if child not in node_genes:
            raise KeyError(f"Connection {name!r} targets unknown node {child!r}")
        data = _with_neural_defaults(
            dict(spec),
            node_genes[str(child)].joint_type,
            control_mode,
            NeuralSpec(tuple(neural_features), neural_hidden_size),
        )
        connection_genes[name] = ConnectionGene(name=name, **data)

    return Genotype(
        root=root,
        nodes=node_genes,
        connections=connection_genes,
        global_control_freq=global_control_freq,
        control_mode=control_mode,
        neural_features=tuple(neural_features),
        neural_hidden_size=neural_hidden_size,
    )


def load_genotype_from_json(path: str | Path) -> Genotype:
    """Load the normalized genotype JSON schema."""
    with Path(path).open() as file:
        data = json.load(file)

    if any("children" in spec for spec in data.get("nodes", {}).values()):
        raise ValueError(
            "Embedded 'children' is unsupported; use node 'child_connections' "
            "and the top-level 'connections' map"
        )
    if "connections" not in data:
        raise ValueError("Genotype JSON must contain a top-level 'connections' map")
    if isinstance(data.get("archived_nodes", {}), list) or isinstance(
        data.get("archived_connections", {}), list
    ):
        raise ValueError("Archived genes must be serialized as name-keyed maps")

    _warn_for_out_of_bounds_sizes(data.get("nodes", {}).items())
    _warn_for_out_of_bounds_sizes(data.get("archived_nodes", {}).items())
    if "control_mode" not in data:
        valid = ", ".join(CONTROL_MODES)
        raise ValueError(
            f"Genotype JSON must contain a top-level 'control_mode' (one of {valid})"
        )
    control_mode = _validated_control_mode(data["control_mode"])

    nodes = {
        name: NodeGene(name=name, **dict(spec))
        for name, spec in data["nodes"].items()
    }
    archived_nodes = {
        name: NodeGene(name=name, **dict(spec))
        for name, spec in data.get("archived_nodes", {}).items()
    }
    all_nodes = {**archived_nodes, **nodes}
    neural_spec = NeuralSpec(
        tuple(data.get("neural_features", ())), data.get("neural_hidden_size", 16)
    )

    def connection_map(specs: Mapping[str, Mapping[str, Any]]) -> Dict[str, ConnectionGene]:
        result = {}
        for name, spec in specs.items():
            child = spec.get("child")
            joint_type = all_nodes[str(child)].joint_type if child in all_nodes else "hinge"
            result[name] = ConnectionGene(
                name=name,
                **_with_neural_defaults(dict(spec), joint_type, control_mode, neural_spec),
            )
        return result

    genotype = Genotype(
        root=data["root"],
        nodes=nodes,
        connections=connection_map(data["connections"]),
        global_control_freq=data.get("global_control_freq", 1.0),
        control_mode=control_mode,
        global_neurons=list(data.get("global_neurons", [])),
        neural_features=neural_spec.features,
        neural_hidden_size=neural_spec.hidden_size,
        archived_nodes=archived_nodes,
        archived_connections=connection_map(data.get("archived_connections", {})),
    )
    return genotype


def convert_control_mode(genotype: Genotype, control_mode: str) -> Genotype:
    """Return a copy of ``genotype`` switched to ``control_mode``.

    Sine parameters are reset to inert values (zero amplitude). Neural
    parameters are cleared, or zero-initialized when converting to neural, and
    graph brains are emptied when converting to graph, so the converted
    creature starts motionless. Active and archived connections are both
    converted; the input genotype is not modified.
    """
    control_mode = _validated_control_mode(control_mode)
    converted = copy.deepcopy(genotype)
    if converted.control_mode == control_mode:
        return converted
    converted.control_mode = control_mode
    converted.global_control_freq = INERT_GLOBAL_CONTROL_FREQ
    if control_mode == "graph":
        # Brains start empty (motionless); the first mutation seeds them.
        converted.global_neurons = []
        for node in (*converted.nodes.values(), *converted.archived_nodes.values()):
            node.brain = BrainGene()
    all_nodes = {**converted.archived_nodes, **converted.nodes}
    for connections in (converted.connections, converted.archived_connections):
        for connection in connections.values():
            for field_name, value in INERT_SINE_CONTROL.items():
                setattr(connection, field_name, value)
            neural = {}
            if control_mode == "neural":
                child = all_nodes.get(connection.child)
                neural = _with_neural_defaults(
                    {"axis": connection.axis},
                    child.joint_type if child is not None else "hinge",
                    control_mode,
                    converted.neural_spec,
                )
            for field_name in NEURAL_FIELDS:
                setattr(connection, field_name, neural.get(field_name, ()))
    return converted


def configure_neural(
    genotype: Genotype,
    features: Sequence[str] = (),
    hidden_size: int = 16,
) -> Genotype:
    """Return a copy of a neural genotype with a new network shape and zero weights.

    Every connection (active and archived) gets zero-initialized tensors sized
    for the new ``features`` and ``hidden_size`` (eye weights are cleared), so
    the creature starts motionless; bodies are unchanged. Raises for a non-neural genotype.
    """
    if genotype.control_mode != "neural":
        raise ValueError("configure_neural needs a genotype in neural control mode")
    configured = copy.deepcopy(genotype)
    spec = NeuralSpec(tuple(features), hidden_size)
    configured.neural_features = spec.features
    configured.neural_hidden_size = spec.hidden_size
    all_nodes = {**configured.archived_nodes, **configured.nodes}
    for connections in (configured.connections, configured.archived_connections):
        for connection in connections.values():
            child = all_nodes.get(connection.child)
            joint_type = child.joint_type if child is not None else "hinge"
            if joint_type not in NEURAL_INPUT_DIMS:
                continue
            (
                connection.neural_w1,
                connection.neural_b1,
                connection.neural_w2,
                connection.neural_b2,
            ) = zero_neural_parameters(joint_type, spec)
            connection.neural_eye_w1 = ()
    return configured


def save_genotype_to_json(genotype: Genotype, path: str | Path) -> None:
    data = genotype_to_dict(genotype)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def genotype_to_dict(genotype: Genotype) -> Dict[str, Any]:
    genotype.validate_node_names()
    genotype.validate_connection_names()
    genotype.validate_references()
    return {
        "root": genotype.root,
        "global_control_freq": genotype.global_control_freq,
        "control_mode": genotype.control_mode,
        "neural_features": list(genotype.neural_features),
        "neural_hidden_size": genotype.neural_hidden_size,
        "global_neurons": [asdict(neuron) for neuron in genotype.global_neurons],
        "nodes": {name: _gene_to_dict(node) for name, node in genotype.nodes.items()},
        "connections": {
            name: _gene_to_dict(connection)
            for name, connection in genotype.connections.items()
        },
        "archived_nodes": {
            name: _gene_to_dict(node)
            for name, node in genotype.archived_nodes.items()
        },
        "archived_connections": {
            name: _gene_to_dict(connection)
            for name, connection in genotype.archived_connections.items()
        },
    }


def _gene_to_dict(gene: NodeGene | ConnectionGene) -> Dict[str, Any]:
    data = asdict(gene)
    data.pop("name")
    if data.get("mesh", ()) is None:
        data.pop("mesh")  # only mesh shapes carry one
    for field_name in list(data):
        if field_name.startswith("_"):
            data.pop(field_name)
    return data


def _validated_control_mode(control_mode: Any) -> str:
    if control_mode not in CONTROL_MODES:
        valid = ", ".join(CONTROL_MODES)
        raise ValueError(f"Unknown control mode {control_mode!r}; expected one of {valid}")
    return str(control_mode)


def _with_neural_defaults(
    connection_data: Mapping[str, Any],
    joint_type: str,
    control_mode: str,
    neural_spec: NeuralSpec | None = None,
) -> Dict[str, Any]:
    normalized = dict(connection_data)
    if "orientation" not in normalized:
        normalized["orientation"] = orientation_for_parent_face(
            normalized.get("parent_face", "+x")
        )
    if control_mode != "neural":
        return normalized
    if "neural_output_axes" not in normalized:
        output_count = len(normalized.get("neural_b2", ()))
        if output_count == 3 or joint_type == "ball":
            normalized["neural_output_axes"] = BALL_NEURAL_AXES
        elif output_count == 1 or joint_type in {"hinge", "slide"}:
            normalized["neural_output_axes"] = (
                tuple(normalized.get("axis", (0.0, 1.0, 0.0))),
            )
    neural_spec = neural_spec or NeuralSpec()
    if (
        "neural_w1" in normalized
        and joint_type in NEURAL_INPUT_DIMS
        and not neural_spec.features
    ):
        normalized["neural_w1"] = pad_legacy_neural_w1(joint_type, normalized["neural_w1"])
    if joint_type == "fixed" or all(
        field in normalized for field in ("neural_w1", "neural_b1", "neural_w2", "neural_b2")
    ):
        return normalized
    w1, b1, w2, b2 = zero_neural_parameters(joint_type, neural_spec)
    normalized.setdefault("neural_w1", w1)
    normalized.setdefault("neural_b1", b1)
    normalized.setdefault("neural_w2", w2)
    normalized.setdefault("neural_b2", b2)
    return normalized


def _warn_for_out_of_bounds_sizes(
    named_specs: Iterable[tuple[str, Mapping[str, Any]]],
) -> None:
    for name, spec in named_specs:
        values = [
            float(value)
            for value in spec.get("size", ())
            if float(value) < MIN_BODY_SIZE or float(value) > MAX_BODY_SIZE
        ]
        if values:
            warnings.warn(
                f"Body part {name!r} has size component(s) {values} outside the "
                f"recommended range [{MIN_BODY_SIZE}, {MAX_BODY_SIZE}]; values "
                "are being loaded unchanged.",
                UserWarning,
                stacklevel=2,
            )
