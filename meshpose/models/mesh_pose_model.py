"""Full MeshPose model: end-to-end mesh+armature understanding → text-driven posing."""

from __future__ import annotations

import torch
import torch.nn as nn

from .mesh_encoder import MeshArmatureEncoder
from .text_encoder import TextEncoder
from .pose_predictor import PosePredictor


class MeshPoseModel(nn.Module):
    """End-to-end model: 3D structure + text prompt → bone transforms.

    Architecture:
        1. MeshArmatureEncoder: GNN encodes mesh topology + skeleton hierarchy
        2. TextEncoder: CLIP encodes pose description
        3. PosePredictor: FiLM-conditioned MLP predicts per-bone transforms
    """

    def __init__(self, config: dict):
        super().__init__()
        mc = config["model"]

        self.structure_encoder = MeshArmatureEncoder(
            node_feat_dim=mc["mesh_encoder"]["node_feat_dim"],
            edge_feat_dim=mc["mesh_encoder"]["edge_feat_dim"],
            hidden_dim=mc["mesh_encoder"]["hidden_dim"],
            num_gnn_layers=mc["mesh_encoder"]["num_gnn_layers"],
            num_skel_layers=mc["skeleton_encoder"]["num_layers"],
            bone_feat_dim=mc["skeleton_encoder"]["bone_feat_dim"],
            pooling=mc["mesh_encoder"]["pooling"],
        )

        self.text_encoder = TextEncoder(
            model_name=mc["text_encoder"]["model_name"],
            embed_dim=mc["text_encoder"]["embed_dim"],
            freeze=mc["text_encoder"]["freeze"],
        )

        self.pose_predictor = PosePredictor(
            structure_dim=mc["mesh_encoder"]["hidden_dim"],
            text_dim=mc["text_encoder"]["embed_dim"],
            hidden_dim=mc["pose_predictor"]["hidden_dim"],
            num_layers=mc["pose_predictor"]["num_layers"],
            dropout=mc["pose_predictor"]["dropout"],
        )

    def forward(
        self,
        vertices: torch.Tensor,
        normals: torch.Tensor,
        mesh_edges: torch.Tensor,
        bone_positions: torch.Tensor,
        bone_rest_matrices: torch.Tensor,
        skeleton_edges: torch.Tensor,
        skin_weights: torch.Tensor | None,
        descriptions: list[str],
    ) -> dict[str, torch.Tensor]:
        """Full forward pass.

        Note: Currently handles single-sample (no batching across different
        mesh topologies). Use per-sample forward in training loop.
        """
        # Encode 3D structure
        bone_features, global_feature = self.structure_encoder(
            vertices, normals, mesh_edges,
            bone_positions, bone_rest_matrices, skeleton_edges,
            skin_weights,
        )

        # Encode text
        text_embedding = self.text_encoder(descriptions)  # (1, embed_dim)

        # Predict pose
        pose = self.pose_predictor(bone_features, text_embedding.squeeze(0))

        return pose

    def encode_structure(
        self,
        vertices: torch.Tensor,
        normals: torch.Tensor,
        mesh_edges: torch.Tensor,
        bone_positions: torch.Tensor,
        bone_rest_matrices: torch.Tensor,
        skeleton_edges: torch.Tensor,
        skin_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode just the 3D structure (can be cached for multiple prompts)."""
        return self.structure_encoder(
            vertices, normals, mesh_edges,
            bone_positions, bone_rest_matrices, skeleton_edges,
            skin_weights,
        )

    def predict_pose(
        self,
        bone_features: torch.Tensor,
        description: str,
    ) -> dict[str, torch.Tensor]:
        """Predict pose from pre-computed structure + new text prompt."""
        text_embedding = self.text_encoder([description])
        return self.pose_predictor(bone_features, text_embedding.squeeze(0))
