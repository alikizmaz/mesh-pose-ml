"""Tests for rotation utilities."""

import torch
from meshpose.utils.rotation import (
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
    quaternion_to_matrix,
    matrix_to_quaternion,
)


def test_rotation_6d_roundtrip():
    """6D → matrix → 6D should recover the original rotation."""
    # Random rotation matrices via QR decomposition
    rand = torch.randn(5, 3, 3)
    q, r = torch.linalg.qr(rand)
    # Ensure proper rotation (det = +1)
    det = torch.det(q)
    q = q * det.sign().unsqueeze(-1).unsqueeze(-1)

    rot_6d = matrix_to_rotation_6d(q)
    recovered = rotation_6d_to_matrix(rot_6d)

    assert torch.allclose(q, recovered, atol=1e-5), "6D roundtrip failed"


def test_identity_rotation_6d():
    """Identity matrix should map to [1,0,0, 0,1,0] in 6D."""
    eye = torch.eye(3).unsqueeze(0)
    rot_6d = matrix_to_rotation_6d(eye)
    expected = torch.tensor([[1, 0, 0, 0, 1, 0]], dtype=torch.float32)
    assert torch.allclose(rot_6d, expected, atol=1e-6)


def test_quaternion_roundtrip():
    """quaternion → matrix → quaternion should recover (up to sign)."""
    q = torch.randn(10, 4)
    q = q / q.norm(dim=-1, keepdim=True)

    mat = quaternion_to_matrix(q)
    q_recovered = matrix_to_quaternion(mat)

    # Quaternions are equivalent up to sign
    dot = (q * q_recovered).sum(dim=-1).abs()
    assert torch.allclose(dot, torch.ones(10), atol=1e-4), "Quaternion roundtrip failed"
