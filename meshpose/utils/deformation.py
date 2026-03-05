"""Mesh deformation utilities with crease prevention.

Implements multiple skinning algorithms:
- LBS (Linear Blend Skinning): fast but creases at joints
- DQS (Dual Quaternion Skinning): volume-preserving, no candy-wrapper effect
- LBS+DQS blend: best of both worlds

Also includes corrective smoothing to fix remaining artifacts.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def lbs_deform(
    vertices: np.ndarray,        # (V, 3)
    skin_weights: np.ndarray,    # (V, B)
    bone_transforms: np.ndarray, # (B, 4, 4) final pose transforms
    rest_matrices: np.ndarray,   # (B, 4, 4) rest transforms
) -> np.ndarray:
    """Standard Linear Blend Skinning.

    Fast but causes volume loss and candy-wrapper artifacts at extreme rotations.
    """
    num_bones = bone_transforms.shape[0]
    rest_inv = np.linalg.inv(rest_matrices)
    full_transforms = bone_transforms @ rest_inv  # (B, 4, 4)

    verts_homo = np.concatenate([
        vertices, np.ones((vertices.shape[0], 1), dtype=np.float32)
    ], axis=-1)  # (V, 4)

    deformed = np.zeros_like(vertices)
    for j in range(num_bones):
        w = skin_weights[:, j:j+1]  # (V, 1)
        transformed = (full_transforms[j] @ verts_homo.T).T[:, :3]  # (V, 3)
        deformed += w * transformed

    return deformed


def _matrix_to_dual_quaternion(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 4x4 transform to dual quaternion (q_real, q_dual).

    Returns:
        q_real: (4,) rotation quaternion [w, x, y, z]
        q_dual: (4,) dual part encoding translation
    """
    rot = Rotation.from_matrix(matrix[:3, :3])
    q_real = rot.as_quat(scalar_first=True)  # [w, x, y, z]
    t = matrix[:3, 3]

    # Dual part: q_dual = 0.5 * t_quat * q_real
    # where t_quat = [0, tx, ty, tz]
    w, x, y, z = q_real
    tx, ty, tz = t
    q_dual = 0.5 * np.array([
        -tx * x - ty * y - tz * z,
         tx * w + ty * z - tz * y,
        -tx * z + ty * w + tz * x,
         tx * y - ty * x + tz * w,
    ], dtype=np.float32)

    return q_real.astype(np.float32), q_dual.astype(np.float32)


def _dual_quaternion_to_transform(
    q_real: np.ndarray, q_dual: np.ndarray
) -> np.ndarray:
    """Convert dual quaternion back to 4x4 transform."""
    # Normalize
    norm = np.linalg.norm(q_real)
    if norm < 1e-8:
        return np.eye(4, dtype=np.float32)
    q_real = q_real / norm
    q_dual = q_dual / norm

    # Rotation from real part
    rot = Rotation.from_quat(q_real, scalar_first=True)
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rot.as_matrix().astype(np.float32)

    # Translation from dual part: t = 2 * q_dual * conj(q_real)
    w, x, y, z = q_real
    dw, dx, dy, dz = q_dual
    matrix[0, 3] = 2 * (-dw * x + dx * w - dy * z + dz * y)
    matrix[1, 3] = 2 * (-dw * y + dx * z + dy * w - dz * x)
    matrix[2, 3] = 2 * (-dw * z - dx * y + dy * x + dz * w)

    return matrix


def dqs_deform(
    vertices: np.ndarray,        # (V, 3)
    skin_weights: np.ndarray,    # (V, B)
    bone_transforms: np.ndarray, # (B, 4, 4)
    rest_matrices: np.ndarray,   # (B, 4, 4)
) -> np.ndarray:
    """Dual Quaternion Skinning — volume-preserving, no candy-wrapper effect.

    Blends rotations in dual quaternion space, which avoids the volume collapse
    that LBS causes at joints with large rotation angles.
    """
    num_verts = vertices.shape[0]
    num_bones = bone_transforms.shape[0]

    rest_inv = np.linalg.inv(rest_matrices)
    full_transforms = bone_transforms @ rest_inv

    # Convert all bone transforms to dual quaternions
    dq_reals = np.zeros((num_bones, 4), dtype=np.float32)
    dq_duals = np.zeros((num_bones, 4), dtype=np.float32)
    for j in range(num_bones):
        dq_reals[j], dq_duals[j] = _matrix_to_dual_quaternion(full_transforms[j])

    # Ensure consistent quaternion hemisphere (prevent sign flips)
    for j in range(1, num_bones):
        if np.dot(dq_reals[0], dq_reals[j]) < 0:
            dq_reals[j] = -dq_reals[j]
            dq_duals[j] = -dq_duals[j]

    # Blend dual quaternions per vertex
    blended_real = skin_weights @ dq_reals  # (V, 4)
    blended_dual = skin_weights @ dq_duals  # (V, 4)

    # Normalize and apply
    verts_homo = np.concatenate([
        vertices, np.ones((num_verts, 1), dtype=np.float32)
    ], axis=-1)

    deformed = np.zeros_like(vertices)
    for vi in range(num_verts):
        transform = _dual_quaternion_to_transform(blended_real[vi], blended_dual[vi])
        deformed[vi] = (transform @ verts_homo[vi])[:3]

    return deformed


def blended_deform(
    vertices: np.ndarray,
    skin_weights: np.ndarray,
    bone_transforms: np.ndarray,
    rest_matrices: np.ndarray,
    dqs_factor: float = 0.7,
) -> np.ndarray:
    """Blended LBS + DQS deformation.

    Args:
        dqs_factor: 0.0 = pure LBS, 1.0 = pure DQS, 0.7 = good default blend
    """
    lbs_result = lbs_deform(vertices, skin_weights, bone_transforms, rest_matrices)
    dqs_result = dqs_deform(vertices, skin_weights, bone_transforms, rest_matrices)
    return (1 - dqs_factor) * lbs_result + dqs_factor * dqs_result


def corrective_smooth(
    deformed: np.ndarray,
    rest_vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 2,
    factor: float = 0.3,
    delta_threshold: float = 0.01,
) -> np.ndarray:
    """Post-deformation corrective smoothing.

    Only smooths vertices that have deformed significantly relative to their
    neighbors, targeting crease artifacts without over-smoothing flat areas.

    Args:
        deformed: (V, 3) deformed vertex positions
        rest_vertices: (V, 3) original rest-pose positions
        faces: (F, 3) triangle indices
        iterations: smoothing passes
        factor: blend factor per pass
        delta_threshold: only smooth verts where neighbor delta variance is high
    """
    result = deformed.copy()
    num_verts = result.shape[0]

    # Build adjacency
    adj: list[list[int]] = [[] for _ in range(num_verts)]
    for face in faces:
        for i in range(3):
            a, b = int(face[i]), int(face[(i + 1) % 3])
            adj[a].append(b)
            adj[b].append(a)

    # Compute deformation deltas (how much each vert moved)
    deltas = np.linalg.norm(deformed - rest_vertices, axis=1)  # (V,)

    for iteration in range(iterations):
        smoothed = result.copy()
        for vi in range(num_verts):
            neighbors = adj[vi]
            if not neighbors:
                continue

            # Check if this vertex is at a crease: high variance in neighbor deltas
            neighbor_deltas = deltas[neighbors]
            delta_variance = neighbor_deltas.var()

            if delta_variance < delta_threshold:
                continue  # flat area, skip

            # Smooth toward neighbor average
            neighbor_avg = result[neighbors].mean(axis=0)
            smoothed[vi] = (1 - factor) * result[vi] + factor * neighbor_avg

        result = smoothed

    return result


def deform_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    skin_weights: np.ndarray,
    bone_transforms: np.ndarray,
    rest_matrices: np.ndarray,
    method: str = "blended",
    dqs_factor: float = 0.7,
    corrective_iterations: int = 2,
    corrective_factor: float = 0.3,
) -> np.ndarray:
    """Full deformation pipeline: skinning + corrective smoothing.

    Args:
        method: "lbs", "dqs", or "blended"
        dqs_factor: blend factor for "blended" method
        corrective_iterations: passes of post-deformation smoothing (0 to disable)
    """
    if method == "lbs":
        deformed = lbs_deform(vertices, skin_weights, bone_transforms, rest_matrices)
    elif method == "dqs":
        deformed = dqs_deform(vertices, skin_weights, bone_transforms, rest_matrices)
    elif method == "blended":
        deformed = blended_deform(
            vertices, skin_weights, bone_transforms, rest_matrices, dqs_factor
        )
    else:
        raise ValueError(f"Unknown deformation method: {method}")

    if corrective_iterations > 0:
        deformed = corrective_smooth(
            deformed, vertices, faces,
            iterations=corrective_iterations,
            factor=corrective_factor,
        )

    return deformed
