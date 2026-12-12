"""Tests for evc3d.genes: gene constructor validation."""

import pytest

from evc3d.genes import ConnectionGene


def test_connection_rejects_invalid_surface_attachment():
    with pytest.raises(ValueError, match="Unknown parent face"):
        ConnectionGene(child="child", axis=(0, 1, 0), parent_face="front")

    with pytest.raises(ValueError, match="between -1 and 1"):
        ConnectionGene(
            child="child",
            axis=(0, 1, 0),
            surface_uv=(1.1, 0.0),
        )

    with pytest.raises(ValueError, match="child_surface_uv must contain exactly two"):
        ConnectionGene(child="child", axis=(0, 1, 0), child_surface_uv=(0.0,))

    with pytest.raises(ValueError, match="child_surface_uv coordinates must be finite"):
        ConnectionGene(
            child="child",
            axis=(0, 1, 0),
            child_surface_uv=(0.0, float("nan")),
        )

    with pytest.raises(ValueError, match="child_surface_uv coordinates must be between"):
        ConnectionGene(
            child="child",
            axis=(0, 1, 0),
            child_surface_uv=(0.0, -1.1),
        )


def test_connection_rejects_invalid_child_orientation():
    with pytest.raises(ValueError, match="orientation must contain exactly three"):
        ConnectionGene(child="child", axis=(0, 1, 0), orientation=(0.0, 0.0))

    with pytest.raises(ValueError, match="orientation angles must be finite"):
        ConnectionGene(child="child", axis=(0, 1, 0), orientation=(0.0, float("nan"), 0.0))

    with pytest.raises(ValueError, match="within 90 degrees"):
        ConnectionGene(
            child="child",
            axis=(0, 1, 0),
            parent_face="+y",
            orientation=(0.0, 0.0, 0.0),
        )

    with pytest.raises(ValueError, match="within 90 degrees"):
        ConnectionGene(
            child="child",
            axis=(0, 1, 0),
            parent_face="+x",
            orientation=(0.0, 0.0, 90.0),
        )


def test_eye_parts_are_spheres_and_only_eyes_are():
    from evc3d.genes import EYE_RADIUS, NodeGene

    eye = NodeGene("eye", (0.05, 0.2, 0.3), joint_type="fixed", shape="sphere", part="eye")
    assert eye.size == (EYE_RADIUS,) * 3 == (0.01, 0.01, 0.01)  # one fixed size
    assert NodeGene("body", (0.1, 0.1, 0.1)).part == "body"
    with pytest.raises(ValueError, match="eye part must have shape"):
        NodeGene("eye", (0.05, 0.05, 0.05), joint_type="fixed", shape="box", part="eye")
    # Eyes attach rigidly and carry no children.
    with pytest.raises(ValueError, match="joint_type 'fixed'"):
        NodeGene("eye", (0.01, 0.01, 0.01), joint_type="hinge", shape="sphere", part="eye")
    with pytest.raises(ValueError, match="child connections"):
        NodeGene(
            "eye", (0.01, 0.01, 0.01), joint_type="fixed", shape="sphere", part="eye",
            child_connections=["limb"],
        )
    with pytest.raises(ValueError, match="eye part must have shape"):
        NodeGene("ball", (0.05, 0.05, 0.05), shape="sphere")
    with pytest.raises(ValueError, match="Unknown part type"):
        NodeGene("ear", (0.05, 0.05, 0.05), part="ear")


def test_connection_eye_weights_must_be_a_rectangular_finite_matrix():
    connection = ConnectionGene(
        child="child", axis=(0, 1, 0), neural_eye_w1=[[1, 2, 3], [4, 5, 6]]
    )
    assert connection.neural_eye_w1 == ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
    with pytest.raises(ValueError, match="same length"):
        ConnectionGene(child="child", axis=(0, 1, 0), neural_eye_w1=[[1, 2, 3], [4]])
    with pytest.raises(ValueError, match="finite"):
        ConnectionGene(child="child", axis=(0, 1, 0), neural_eye_w1=[[float("nan")]])


def test_the_root_cannot_be_an_eye():
    from evc3d.genes import NodeGene
    from evc3d.genotype import Genotype

    eye = NodeGene("eye", (0.01, 0.01, 0.01), joint_type="fixed", shape="sphere", part="eye")
    with pytest.raises(ValueError, match="root node cannot be an eye"):
        Genotype(root="eye", nodes={"eye": eye})
