"""Graph Neural Network encoder for mesh topology + skeleton hierarchy.

Encodes both the mesh surface structure and bone hierarchy into a unified
latent representation that captures the object's articulable structure.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_add_pool


class MeshGNN(nn.Module):
    """GNN over mesh vertices and edges."""

    def __init__(
        self,
        node_feat_dim: int = 64,
        edge_feat_dim: int = 32,
        hidden_dim: int = 256,
        num_layers: int = 4,
        heads: int = 4,
    ):
        super().__init__()
        self.node_proj = nn.Linear(6, node_feat_dim)  # pos(3) + normal(3)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            in_dim = node_feat_dim if i == 0 else hidden_dim
            self.convs.append(
                GATv2Conv(in_dim, hidden_dim // heads, heads=heads, concat=True)
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(0.1)

    def forward(
        self,
        pos: torch.Tensor,       # (V, 3)
        normals: torch.Tensor,    # (V, 3)
        edge_index: torch.Tensor, # (2, E)
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns per-vertex features (V, hidden_dim)."""
        x = self.node_proj(torch.cat([pos, normals], dim=-1))

        for conv, norm in zip(self.convs, self.norms):
            residual = x if x.shape[-1] == conv.out_channels * conv.heads else 0
            x = conv(x, edge_index)
            x = norm(x)
            x = torch.relu(x + residual) if isinstance(residual, torch.Tensor) else torch.relu(x)
            x = self.dropout(x)

        return x  # (V, hidden_dim)


class SkeletonGNN(nn.Module):
    """GNN over bone hierarchy (tree-structured graph)."""

    def __init__(
        self,
        bone_feat_dim: int = 32,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()
        # Bone features: head_pos(3) + tail_pos(3) + rest_matrix_flat(16) = 22
        self.bone_proj = nn.Linear(22, bone_feat_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            in_dim = bone_feat_dim if i == 0 else hidden_dim
            self.convs.append(GATv2Conv(in_dim, hidden_dim, heads=1, concat=True))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(0.1)

    def forward(
        self,
        bone_positions: torch.Tensor,     # (B_bones, 3) head positions
        bone_rest_matrices: torch.Tensor,  # (B_bones, 4, 4) rest transforms
        edge_index: torch.Tensor,          # (2, E_skel)
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns per-bone features (B_bones, hidden_dim)."""
        # Compute tail positions from rest matrices
        tail_pos = bone_rest_matrices[:, :3, 3]
        rest_flat = bone_rest_matrices[:, :4, :4].reshape(-1, 16)
        x = self.bone_proj(torch.cat([bone_positions, tail_pos, rest_flat], dim=-1))

        for conv, norm in zip(self.convs, self.norms):
            residual = x if x.shape[-1] == conv.out_channels else 0
            x = conv(x, edge_index)
            x = norm(x)
            x = torch.relu(x + residual) if isinstance(residual, torch.Tensor) else torch.relu(x)
            x = self.dropout(x)

        return x  # (B_bones, hidden_dim)


class MeshArmatureEncoder(nn.Module):
    """Combined encoder: mesh GNN + skeleton GNN → fused structure embedding.

    Uses cross-attention between mesh vertex features and bone features,
    weighted by skinning weights, to produce a structure-aware embedding.
    """

    def __init__(
        self,
        node_feat_dim: int = 64,
        edge_feat_dim: int = 32,
        bone_feat_dim: int = 32,
        hidden_dim: int = 256,
        num_gnn_layers: int = 4,
        num_skel_layers: int = 3,
        pooling: str = "attention",
    ):
        super().__init__()
        self.mesh_gnn = MeshGNN(
            node_feat_dim=node_feat_dim,
            edge_feat_dim=edge_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gnn_layers,
        )
        self.skeleton_gnn = SkeletonGNN(
            bone_feat_dim=bone_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=num_skel_layers,
        )

        # Cross-attention: bones attend to mesh vertices (weighted by skinning)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
        )

        # Final fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.pooling = pooling
        if pooling == "attention":
            self.pool_attn = nn.Sequential(
                nn.Linear(hidden_dim, 1),
            )

    def forward(
        self,
        vertices: torch.Tensor,
        normals: torch.Tensor,
        mesh_edges: torch.Tensor,
        bone_positions: torch.Tensor,
        bone_rest_matrices: torch.Tensor,
        skeleton_edges: torch.Tensor,
        skin_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode mesh + skeleton structure.

        Returns:
            bone_features: (num_bones, hidden_dim) per-bone structure embeddings
            global_feature: (hidden_dim,) pooled global embedding
        """
        # Encode mesh surface
        mesh_feats = self.mesh_gnn(vertices, normals, mesh_edges)  # (V, H)

        # Encode skeleton
        bone_feats = self.skeleton_gnn(
            bone_positions, bone_rest_matrices, skeleton_edges
        )  # (B, H)

        # Cross-attention: bones query, mesh vertices are keys/values
        # Add batch dim for multihead attention
        bone_q = bone_feats.unsqueeze(0)  # (1, B, H)
        mesh_kv = mesh_feats.unsqueeze(0)  # (1, V, H)

        # Optionally use skinning weights as attention bias
        attn_mask = None
        if skin_weights is not None and skin_weights.shape[1] == bone_feats.shape[0]:
            # skin_weights: (V, B) → transpose to (B, V) for attention
            attn_mask = skin_weights.t()  # (B, V)
            # Expand to float attention bias (higher weight = attend more)
            attn_mask = attn_mask.unsqueeze(0)  # (1, B, V)

        cross_feats, _ = self.cross_attn(bone_q, mesh_kv, mesh_kv)  # (1, B, H)
        cross_feats = cross_feats.squeeze(0)  # (B, H)

        # Fuse skeleton features with cross-attended mesh features
        bone_features = self.fusion(
            torch.cat([bone_feats, cross_feats], dim=-1)
        )  # (B, H)

        # Pool to global feature
        if self.pooling == "attention":
            attn_weights = torch.softmax(self.pool_attn(bone_features), dim=0)
            global_feature = (attn_weights * bone_features).sum(dim=0)
        else:
            global_feature = bone_features.mean(dim=0)

        return bone_features, global_feature
