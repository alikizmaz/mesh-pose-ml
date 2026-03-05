"""Skinning weight validation, normalization, and repair utilities.

Prevents deformation artifacts (creases, tearing, collapsing) caused by:
- Unnormalized weights (don't sum to 1.0 per vertex)
- Unweighted vertices (no bone influence at all)
- Too many/few bone influences per vertex
- Abrupt weight transitions between adjacent vertices (hard edges)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

logger = logging.getLogger(__name__)


@dataclass
class WeightMapDiagnostics:
    """Results from weight map validation."""
    num_vertices: int
    num_bones: int
    unnormalized_count: int          # verts where weights don't sum to ~1.0
    unweighted_count: int            # verts with zero total weight
    max_influences_per_vert: int
    avg_influences_per_vert: float
    hard_edge_count: int             # adjacent verts with abrupt weight jumps
    max_weight_gradient: float       # steepest weight change across an edge
    issues: list[str]


def validate_weights(
    skin_weights: np.ndarray,
    faces: np.ndarray,
    tolerance: float = 0.01,
    gradient_threshold: float = 0.5,
) -> WeightMapDiagnostics:
    """Analyze weight map for common issues that cause creases.

    Args:
        skin_weights: (V, B) weight matrix
        faces: (F, 3) face indices for adjacency
        tolerance: how far from 1.0 a vertex weight sum can be
        gradient_threshold: max acceptable weight change across one edge
    """
    num_verts, num_bones = skin_weights.shape
    issues = []

    # Check normalization
    weight_sums = skin_weights.sum(axis=1)
    unnormalized = np.abs(weight_sums - 1.0) > tolerance
    unnormalized_count = int(unnormalized.sum())
    if unnormalized_count > 0:
        issues.append(
            f"{unnormalized_count} vertices have unnormalized weights "
            f"(range: {weight_sums.min():.3f} - {weight_sums.max():.3f})"
        )

    # Check unweighted
    unweighted = weight_sums < 1e-6
    unweighted_count = int(unweighted.sum())
    if unweighted_count > 0:
        issues.append(f"{unweighted_count} vertices have no bone influence (will collapse to origin)")

    # Influence counts
    influences = (skin_weights > 1e-4).sum(axis=1)
    max_inf = int(influences.max())
    avg_inf = float(influences.mean())

    # Check weight gradients across edges (detects hard creases)
    edges = _extract_edges(faces)
    hard_edge_count = 0
    max_gradient = 0.0
    if edges.shape[0] > 0:
        v0_weights = skin_weights[edges[:, 0]]  # (E, B)
        v1_weights = skin_weights[edges[:, 1]]  # (E, B)
        gradients = np.abs(v0_weights - v1_weights).max(axis=1)  # (E,)
        max_gradient = float(gradients.max())
        hard_edge_count = int((gradients > gradient_threshold).sum())
        if hard_edge_count > 0:
            issues.append(
                f"{hard_edge_count} edges have abrupt weight transitions "
                f"(max gradient: {max_gradient:.3f}, threshold: {gradient_threshold})"
            )

    return WeightMapDiagnostics(
        num_vertices=num_verts,
        num_bones=num_bones,
        unnormalized_count=unnormalized_count,
        unweighted_count=unweighted_count,
        max_influences_per_vert=max_inf,
        avg_influences_per_vert=avg_inf,
        hard_edge_count=hard_edge_count,
        max_weight_gradient=max_gradient,
        issues=issues,
    )


def normalize_weights(
    skin_weights: np.ndarray,
    min_weight: float = 1e-4,
) -> np.ndarray:
    """Normalize weights so each vertex sums to 1.0.

    Clamps tiny weights to zero first, then renormalizes.
    """
    weights = skin_weights.copy()

    # Zero out negligible weights
    weights[weights < min_weight] = 0.0

    # Normalize per vertex
    sums = weights.sum(axis=1, keepdims=True)
    valid = sums.squeeze() > 1e-8
    weights[valid] = weights[valid] / sums[valid]

    return weights


def fix_unweighted_vertices(
    skin_weights: np.ndarray,
    vertices: np.ndarray,
    bone_positions: np.ndarray,
    faces: np.ndarray,
    max_propagation_steps: int = 10,
) -> np.ndarray:
    """Assign weights to unweighted vertices using geodesic neighbor propagation.

    Strategy:
    1. First try propagating weights from weighted neighbors along mesh edges
    2. For remaining isolated verts, assign to nearest bone by euclidean distance
    """
    weights = skin_weights.copy()
    num_verts = weights.shape[0]

    unweighted = weights.sum(axis=1) < 1e-8

    if not unweighted.any():
        return weights

    logger.info(f"Fixing {unweighted.sum()} unweighted vertices")

    # Build adjacency from faces
    adjacency = _build_adjacency(faces, num_verts)

    # Propagate from weighted neighbors
    for step in range(max_propagation_steps):
        still_unweighted = weights.sum(axis=1) < 1e-8
        if not still_unweighted.any():
            break

        new_weights = weights.copy()
        for vi in np.where(still_unweighted)[0]:
            neighbors = adjacency[vi]
            neighbor_weights = weights[neighbors]
            neighbor_sums = neighbor_weights.sum(axis=1)
            weighted_neighbors = neighbor_sums > 1e-8

            if weighted_neighbors.any():
                # Average the weights of weighted neighbors
                valid_weights = neighbor_weights[weighted_neighbors]
                new_weights[vi] = valid_weights.mean(axis=0)

        weights = new_weights

    # Fallback: assign remaining to nearest bone
    still_unweighted = weights.sum(axis=1) < 1e-8
    if still_unweighted.any() and bone_positions.shape[0] > 0:
        unweighted_verts = vertices[still_unweighted]  # (U, 3)
        dists = np.linalg.norm(
            unweighted_verts[:, None, :] - bone_positions[None, :, :], axis=-1
        )  # (U, B)
        nearest_bone = dists.argmin(axis=1)
        for i, vi in enumerate(np.where(still_unweighted)[0]):
            weights[vi, nearest_bone[i]] = 1.0

    return normalize_weights(weights)


def smooth_weights(
    skin_weights: np.ndarray,
    faces: np.ndarray,
    num_verts: int,
    iterations: int = 3,
    factor: float = 0.5,
    preserve_max: bool = True,
) -> np.ndarray:
    """Laplacian smoothing of skin weights to eliminate hard creases.

    For each iteration, each vertex's weights are blended with its neighbors'.
    This softens abrupt transitions that cause visible creasing.

    Args:
        skin_weights: (V, B) weight matrix
        faces: (F, 3) triangle indices
        num_verts: total vertex count
        iterations: number of smoothing passes
        factor: blend factor (0=no change, 1=full neighbor average)
        preserve_max: if True, never reduce a vertex's dominant bone weight
                      below 0.5 to maintain structural integrity
    """
    weights = skin_weights.copy()
    adjacency = _build_adjacency(faces, num_verts)

    for iteration in range(iterations):
        new_weights = weights.copy()
        for vi in range(num_verts):
            neighbors = adjacency[vi]
            if len(neighbors) == 0:
                continue

            neighbor_avg = weights[neighbors].mean(axis=0)
            blended = (1 - factor) * weights[vi] + factor * neighbor_avg

            if preserve_max:
                # Don't let the dominant bone drop below 0.5
                dominant = weights[vi].argmax()
                if weights[vi, dominant] > 0.5:
                    blended[dominant] = max(blended[dominant], 0.5)

            new_weights[vi] = blended

        weights = normalize_weights(new_weights)

    return weights


def limit_influences(
    skin_weights: np.ndarray,
    max_influences: int = 4,
) -> np.ndarray:
    """Limit each vertex to at most N bone influences.

    Most real-time engines (Unity, Unreal, Godot) cap at 4 influences per vertex.
    Keeping too many small influences wastes precision and can cause micro-creases.
    """
    weights = skin_weights.copy()
    num_verts, num_bones = weights.shape

    if num_bones <= max_influences:
        return normalize_weights(weights)

    for vi in range(num_verts):
        row = weights[vi]
        if (row > 1e-4).sum() <= max_influences:
            continue

        # Keep only the top N influences
        top_indices = np.argsort(row)[-max_influences:]
        mask = np.zeros(num_bones, dtype=bool)
        mask[top_indices] = True
        row[~mask] = 0.0
        weights[vi] = row

    return normalize_weights(weights)


def repair_weight_map(
    skin_weights: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    bone_positions: np.ndarray,
    max_influences: int = 4,
    smooth_iterations: int = 2,
    smooth_factor: float = 0.3,
) -> tuple[np.ndarray, WeightMapDiagnostics, WeightMapDiagnostics]:
    """Full weight map repair pipeline.

    Returns:
        repaired_weights: fixed (V, B) weight matrix
        before_diag: diagnostics before repair
        after_diag: diagnostics after repair
    """
    before = validate_weights(skin_weights, faces)
    if before.issues:
        logger.info(f"Weight map issues found: {before.issues}")

    weights = skin_weights.copy()

    # Step 1: Fix unweighted vertices
    weights = fix_unweighted_vertices(weights, vertices, bone_positions, faces)

    # Step 2: Limit influences
    weights = limit_influences(weights, max_influences)

    # Step 3: Smooth to prevent creases
    weights = smooth_weights(
        weights, faces, vertices.shape[0],
        iterations=smooth_iterations,
        factor=smooth_factor,
    )

    # Step 4: Final normalization
    weights = normalize_weights(weights)

    after = validate_weights(weights, faces)
    if after.issues:
        logger.warning(f"Remaining issues after repair: {after.issues}")
    else:
        logger.info("Weight map repair complete, no issues remaining")

    return weights, before, after


def _extract_edges(faces: np.ndarray) -> np.ndarray:
    """Get unique edges from triangle faces."""
    edges = set()
    for face in faces:
        for i in range(3):
            e = tuple(sorted((int(face[i]), int(face[(i + 1) % 3]))))
            edges.add(e)
    return np.array(sorted(edges), dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64)


def _build_adjacency(faces: np.ndarray, num_verts: int) -> list[np.ndarray]:
    """Build per-vertex adjacency list from faces."""
    adj: list[set[int]] = [set() for _ in range(num_verts)]
    for face in faces:
        for i in range(3):
            a, b = int(face[i]), int(face[(i + 1) % 3])
            adj[a].add(b)
            adj[b].add(a)
    return [np.array(sorted(s), dtype=np.int64) for s in adj]
