"""Tests for skinning weight validation and repair."""

import numpy as np
from meshpose.utils.skinning import (
    validate_weights,
    normalize_weights,
    fix_unweighted_vertices,
    smooth_weights,
    limit_influences,
    repair_weight_map,
)


def _simple_mesh():
    """4-vertex quad with 2 bones."""
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    bone_positions = np.array([[0.5, 0, 0], [0.5, 1, 0]], dtype=np.float32)
    return vertices, faces, bone_positions


def test_validate_healthy_weights():
    _, faces, _ = _simple_mesh()
    weights = np.array([
        [0.8, 0.2],
        [0.7, 0.3],
        [0.3, 0.7],
        [0.2, 0.8],
    ], dtype=np.float32)
    diag = validate_weights(weights, faces)
    assert diag.unnormalized_count == 0
    assert diag.unweighted_count == 0


def test_validate_unnormalized():
    _, faces, _ = _simple_mesh()
    weights = np.array([
        [0.5, 0.2],  # sums to 0.7
        [0.7, 0.3],
        [0.3, 0.7],
        [0.0, 0.0],  # unweighted
    ], dtype=np.float32)
    diag = validate_weights(weights, faces)
    assert diag.unnormalized_count >= 1
    assert diag.unweighted_count == 1
    assert len(diag.issues) > 0


def test_normalize_weights():
    weights = np.array([
        [0.5, 0.2],
        [0.3, 0.3],
    ], dtype=np.float32)
    normed = normalize_weights(weights)
    sums = normed.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-6)


def test_fix_unweighted():
    verts, faces, bone_pos = _simple_mesh()
    weights = np.array([
        [0.8, 0.2],
        [0.7, 0.3],
        [0.0, 0.0],  # unweighted — neighbor of verts 1,3
        [0.2, 0.8],
    ], dtype=np.float32)
    fixed = fix_unweighted_vertices(weights, verts, bone_pos, faces)
    assert fixed[2].sum() > 0.99, "Unweighted vertex should now have weights"


def test_limit_influences():
    weights = np.array([
        [0.3, 0.3, 0.2, 0.1, 0.1],
        [0.5, 0.2, 0.15, 0.1, 0.05],
    ], dtype=np.float32)
    limited = limit_influences(weights, max_influences=3)
    for row in limited:
        assert (row > 1e-4).sum() <= 3
        assert abs(row.sum() - 1.0) < 1e-6


def test_smooth_reduces_gradient():
    """Smoothing should reduce weight jumps between neighbors."""
    _, faces, _ = _simple_mesh()
    # Hard transition: vert 0,1 → bone 0; vert 2,3 → bone 1
    weights = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ], dtype=np.float32)
    before_diag = validate_weights(weights, faces)
    smoothed = smooth_weights(weights, faces, num_verts=4, iterations=3, factor=0.5)
    after_diag = validate_weights(smoothed, faces)
    assert after_diag.max_weight_gradient < before_diag.max_weight_gradient


def test_full_repair():
    verts, faces, bone_pos = _simple_mesh()
    # Bad weights: unnormalized + unweighted + hard edges
    weights = np.array([
        [0.5, 0.1],  # unnormalized
        [1.0, 0.0],  # hard edge to vert 2
        [0.0, 0.0],  # unweighted
        [0.0, 1.0],
    ], dtype=np.float32)
    repaired, before, after = repair_weight_map(
        weights, verts, faces, bone_pos,
        max_influences=4,
        smooth_iterations=2,
    )
    assert before.unweighted_count > 0
    assert after.unweighted_count == 0
    sums = repaired.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-5), f"Not normalized: {sums}"
