"""Rotation representation utilities.

Uses the 6D rotation representation from Zhou et al., "On the Continuity of
Rotation Representations in Neural Networks" (CVPR 2019), which provides a
continuous, singularity-free representation for learning rotations.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to 6D representation.

    Args:
        matrix: (..., 3, 3) rotation matrices.

    Returns:
        (..., 6) 6D rotation vectors (first two columns of the matrix).
    """
    return matrix[..., :2, :].clone().reshape(*matrix.shape[:-2], 6)


def rotation_6d_to_matrix(rot_6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation to rotation matrices.

    Uses Gram-Schmidt orthogonalization to ensure valid SO(3) output.

    Args:
        rot_6d: (..., 6) 6D rotation vectors.

    Returns:
        (..., 3, 3) rotation matrices.
    """
    a1 = rot_6d[..., :3]
    a2 = rot_6d[..., 3:]

    b1 = F.normalize(a1, dim=-1)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    return torch.stack([b1, b2, b3], dim=-1)


def quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """Convert quaternions (w, x, y, z) to rotation matrices.

    Args:
        quaternion: (..., 4) quaternions.

    Returns:
        (..., 3, 3) rotation matrices.
    """
    q = F.normalize(quaternion, dim=-1)
    w, x, y, z = q.unbind(-1)

    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to quaternions (w, x, y, z).

    Args:
        matrix: (..., 3, 3) rotation matrices.

    Returns:
        (..., 4) quaternions.
    """
    batch_shape = matrix.shape[:-2]
    m = matrix.reshape(-1, 3, 3)
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]

    qw = torch.sqrt(torch.clamp(1 + trace, min=1e-8)) / 2
    qx = (m[:, 2, 1] - m[:, 1, 2]) / (4 * qw + 1e-8)
    qy = (m[:, 0, 2] - m[:, 2, 0]) / (4 * qw + 1e-8)
    qz = (m[:, 1, 0] - m[:, 0, 1]) / (4 * qw + 1e-8)

    return torch.stack([qw, qx, qy, qz], dim=-1).reshape(*batch_shape, 4)
