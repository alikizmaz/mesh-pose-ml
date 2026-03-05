"""Tests for MeshArmatureGraph representation."""

import numpy as np
from meshpose.data.representation import Bone, MeshArmatureGraph


def _make_simple_graph():
    """Create a simple triangle mesh with 2-bone skeleton."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    bones = [
        Bone(
            name="root",
            head=np.array([0, 0, 0], dtype=np.float32),
            tail=np.array([0, 0.5, 0], dtype=np.float32),
            parent_index=-1,
            rest_matrix=np.eye(4, dtype=np.float32),
        ),
        Bone(
            name="child",
            head=np.array([0, 0.5, 0], dtype=np.float32),
            tail=np.array([0, 1, 0], dtype=np.float32),
            parent_index=0,
            rest_matrix=np.eye(4, dtype=np.float32),
        ),
    ]
    return MeshArmatureGraph(vertices=verts, faces=faces, bones=bones, name="test")


def test_mesh_edges():
    g = _make_simple_graph()
    edges = g.mesh_edges()
    assert edges.shape == (3, 2), f"Expected 3 edges, got {edges.shape}"


def test_skeleton_edges():
    g = _make_simple_graph()
    edges = g.skeleton_edges()
    assert edges.shape == (1, 2)
    assert edges[0, 0] == 0 and edges[0, 1] == 1


def test_bone_positions():
    g = _make_simple_graph()
    pos = g.bone_positions()
    assert pos.shape == (2, 3)


def test_properties():
    g = _make_simple_graph()
    assert g.num_vertices == 3
    assert g.num_faces == 1
    assert g.num_bones == 2
