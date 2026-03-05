"""Loss functions for pose prediction training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PoseLoss(nn.Module):
    """Combined loss for pose prediction.

    Components:
        1. Rotation loss: geodesic distance between predicted and target rotations
        2. Position loss: L1 on bone position offsets
        3. Smoothness loss: penalizes large differences between parent/child bones
        4. Mesh deformation loss: ensures posed mesh stays physically plausible
    """

    def __init__(
        self,
        rotation_weight: float = 1.0,
        position_weight: float = 0.5,
        smoothness_weight: float = 0.1,
        mesh_deformation_weight: float = 0.3,
    ):
        super().__init__()
        self.rotation_weight = rotation_weight
        self.position_weight = position_weight
        self.smoothness_weight = smoothness_weight
        self.mesh_deformation_weight = mesh_deformation_weight

    def geodesic_rotation_loss(
        self,
        pred_rot: torch.Tensor,    # (B, 3, 3)
        target_rot: torch.Tensor,  # (B, 3, 3)
    ) -> torch.Tensor:
        """Geodesic distance on SO(3) between rotation matrices."""
        # R_diff = R_pred^T @ R_target
        r_diff = torch.bmm(pred_rot.transpose(-1, -2), target_rot)
        # trace(R_diff) = 1 + 2*cos(angle)
        trace = r_diff.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        # Clamp for numerical stability
        cos_angle = (trace - 1) / 2
        cos_angle = torch.clamp(cos_angle, -1 + 1e-7, 1 - 1e-7)
        angle = torch.acos(cos_angle)
        return angle.mean()

    def smoothness_loss(
        self,
        pred_rot: torch.Tensor,        # (num_bones, 3, 3)
        skeleton_edges: torch.Tensor,   # (2, E)
    ) -> torch.Tensor:
        """Penalize large rotation differences between connected bones."""
        if skeleton_edges.numel() == 0:
            return torch.tensor(0.0, device=pred_rot.device)

        parent_rot = pred_rot[skeleton_edges[0]]  # (E, 3, 3)
        child_rot = pred_rot[skeleton_edges[1]]    # (E, 3, 3)

        # Relative rotation between parent and child
        rel_rot = torch.bmm(parent_rot.transpose(-1, -2), child_rot)
        trace = rel_rot.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        cos_angle = (trace - 1) / 2
        cos_angle = torch.clamp(cos_angle, -1 + 1e-7, 1 - 1e-7)
        angle = torch.acos(cos_angle)
        return angle.mean()

    def mesh_deformation_loss(
        self,
        pred_rot: torch.Tensor,           # (num_bones, 3, 3)
        pred_pos: torch.Tensor,            # (num_bones, 3)
        vertices: torch.Tensor,            # (V, 3)
        skin_weights: torch.Tensor,        # (V, num_bones)
        bone_rest_matrices: torch.Tensor,  # (num_bones, 4, 4)
    ) -> torch.Tensor:
        """Penalize extreme mesh deformations via edge length preservation.

        Applies Linear Blend Skinning (LBS) and checks that local geometry
        is preserved by comparing pairwise vertex distances.
        """
        num_bones = pred_rot.shape[0]
        num_verts = vertices.shape[0]

        # Build pose transforms
        pose_transforms = torch.eye(4, device=pred_rot.device).unsqueeze(0).repeat(num_bones, 1, 1)
        pose_transforms[:, :3, :3] = pred_rot
        pose_transforms[:, :3, 3] = pred_pos

        # LBS: deformed_v = sum_j w_j * T_j * v
        # Compute per-bone transformed vertices
        verts_homo = torch.cat([
            vertices,
            torch.ones(num_verts, 1, device=vertices.device),
        ], dim=-1)  # (V, 4)

        rest_inv = torch.inverse(bone_rest_matrices)  # (B, 4, 4)
        full_transforms = torch.bmm(pose_transforms, rest_inv)  # (B, 4, 4)

        # Apply each bone's transform weighted by skinning
        # (B, 4, 4) @ (V, 4, 1) → need to broadcast
        deformed = torch.zeros(num_verts, 3, device=vertices.device)
        for j in range(num_bones):
            w = skin_weights[:, j].unsqueeze(-1)  # (V, 1)
            transformed = (full_transforms[j] @ verts_homo.t()).t()[:, :3]  # (V, 3)
            deformed += w * transformed

        # Sample random vertex pairs and compare distances
        num_samples = min(1000, num_verts)
        idx = torch.randperm(num_verts, device=vertices.device)[:num_samples]
        orig_dists = torch.cdist(vertices[idx], vertices[idx])
        deformed_dists = torch.cdist(deformed[idx], deformed[idx])

        # Relative change in distances
        ratio = (deformed_dists + 1e-8) / (orig_dists + 1e-8)
        return F.mse_loss(ratio, torch.ones_like(ratio))

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        skeleton_edges: torch.Tensor,
        vertices: torch.Tensor | None = None,
        skin_weights: torch.Tensor | None = None,
        bone_rest_matrices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute total loss and components.

        Args:
            predictions: dict with 'rot_matrix' (B,3,3), 'rot_6d' (B,6), 'position' (B,3)
            targets: dict with 'rot_6d' (B,6), 'positions' (B,3)

        Returns:
            dict with 'total', 'rotation', 'position', 'smoothness', 'deformation'
        """
        from ..utils.rotation import rotation_6d_to_matrix

        pred_rot = predictions["rot_matrix"]
        target_rot = rotation_6d_to_matrix(targets["rot_6d"])

        loss_rot = self.geodesic_rotation_loss(pred_rot, target_rot)
        loss_pos = F.l1_loss(predictions["position"], targets["positions"])
        loss_smooth = self.smoothness_loss(pred_rot, skeleton_edges)

        total = (
            self.rotation_weight * loss_rot
            + self.position_weight * loss_pos
            + self.smoothness_weight * loss_smooth
        )

        losses = {
            "rotation": loss_rot,
            "position": loss_pos,
            "smoothness": loss_smooth,
            "total": total,
        }

        # Mesh deformation loss (optional, requires mesh data)
        if (
            vertices is not None
            and skin_weights is not None
            and bone_rest_matrices is not None
            and self.mesh_deformation_weight > 0
        ):
            loss_deform = self.mesh_deformation_loss(
                pred_rot, predictions["position"],
                vertices, skin_weights, bone_rest_matrices,
            )
            total = total + self.mesh_deformation_weight * loss_deform
            losses["deformation"] = loss_deform
            losses["total"] = total

        return losses
