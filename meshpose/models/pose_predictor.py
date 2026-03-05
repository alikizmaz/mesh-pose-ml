"""Pose predictor: maps structure embedding + text embedding → bone transforms.

Predicts per-bone rotation (6D representation) and position offsets that
transform the rest pose into the target pose described by the text prompt.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..utils.rotation import rotation_6d_to_matrix


class PosePredictor(nn.Module):
    """Predict per-bone pose transforms from structure + text conditioning."""

    def __init__(
        self,
        structure_dim: int = 256,
        text_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        # FiLM conditioning: text modulates structure features
        self.film_gamma = nn.Linear(text_dim, structure_dim)
        self.film_beta = nn.Linear(text_dim, structure_dim)

        # Per-bone MLP: predicts rotation (6D) + position offset (3D) = 9D per bone
        layers = []
        in_dim = structure_dim
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)
        self.rot_head = nn.Linear(hidden_dim, 6)   # 6D rotation
        self.pos_head = nn.Linear(hidden_dim, 3)   # position offset

        # Initialize rotation head to predict identity rotation
        nn.init.zeros_(self.rot_head.bias)
        with torch.no_grad():
            # Identity in 6D = [1,0,0, 0,1,0]
            self.rot_head.bias.data = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32)
            self.rot_head.weight.data.zero_()

        nn.init.zeros_(self.pos_head.weight)
        nn.init.zeros_(self.pos_head.bias)

    def forward(
        self,
        bone_features: torch.Tensor,  # (num_bones, structure_dim)
        text_embedding: torch.Tensor,  # (text_dim,) or (1, text_dim)
    ) -> dict[str, torch.Tensor]:
        """Predict pose for each bone.

        Returns dict with:
            rot_6d: (num_bones, 6) rotation in 6D representation
            rot_matrix: (num_bones, 3, 3) rotation matrices
            position: (num_bones, 3) position offsets
        """
        if text_embedding.dim() == 1:
            text_embedding = text_embedding.unsqueeze(0)

        # FiLM conditioning
        gamma = self.film_gamma(text_embedding)  # (1, structure_dim)
        beta = self.film_beta(text_embedding)     # (1, structure_dim)
        conditioned = gamma * bone_features + beta  # (num_bones, structure_dim)

        # Predict per-bone transforms
        h = self.backbone(conditioned)  # (num_bones, hidden_dim)
        rot_6d = self.rot_head(h)       # (num_bones, 6)
        position = self.pos_head(h)     # (num_bones, 3)

        rot_matrix = rotation_6d_to_matrix(rot_6d)  # (num_bones, 3, 3)

        return {
            "rot_6d": rot_6d,
            "rot_matrix": rot_matrix,
            "position": position,
        }
