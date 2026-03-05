"""PyTorch Geometric dataset for mesh+armature pose data."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .parsers import parse_file
from .representation import MeshArmatureGraph
from ..utils.rotation import matrix_to_rotation_6d

logger = logging.getLogger(__name__)


class MeshPoseDataset(Dataset):
    """Dataset of (mesh+armature, pose_description, target_pose) tuples.

    Directory structure expected:
        data_dir/
            models/          # 3D files (.blend, .glb, .fbx, etc.)
            poses/           # JSON files mapping model → pose descriptions + bone transforms
                model_name.json

    Pose JSON format:
        {
            "model_file": "character.blend",
            "object_name": "Armature",
            "poses": [
                {
                    "description": "character waving with right hand raised",
                    "bone_transforms": {
                        "upper_arm.R": [[...4x4 matrix...]],
                        ...
                    }
                }
            ]
        }
    """

    def __init__(
        self,
        data_dir: str | Path,
        max_vertices: int = 10000,
        max_bones: int = 128,
        split: str = "train",
        split_ratios: tuple[float, float, float] = (0.85, 0.10, 0.05),
    ):
        self.data_dir = Path(data_dir)
        self.models_dir = self.data_dir / "models"
        self.poses_dir = self.data_dir / "poses"
        self.max_vertices = max_vertices
        self.max_bones = max_bones

        self.samples: list[dict] = []
        self._load_samples(split, split_ratios)

    def _load_samples(self, split: str, ratios: tuple[float, float, float]):
        """Scan pose JSONs and build sample list."""
        if not self.poses_dir.exists():
            logger.warning(f"Poses directory not found: {self.poses_dir}")
            return

        pose_files = sorted(self.poses_dir.glob("*.json"))
        all_samples = []

        for pf in pose_files:
            with open(pf) as f:
                data = json.load(f)
            model_path = self.models_dir / data["model_file"]
            if not model_path.exists():
                logger.warning(f"Model not found: {model_path}")
                continue
            for pose in data.get("poses", []):
                all_samples.append({
                    "model_path": str(model_path),
                    "object_name": data.get("object_name", ""),
                    "description": pose["description"],
                    "bone_transforms": pose["bone_transforms"],
                })

        # Deterministic split
        n = len(all_samples)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])

        if split == "train":
            self.samples = all_samples[:n_train]
        elif split == "val":
            self.samples = all_samples[n_train : n_train + n_val]
        elif split == "test":
            self.samples = all_samples[n_train + n_val :]
        else:
            raise ValueError(f"Unknown split: {split}")

        logger.info(f"Loaded {len(self.samples)} samples for split={split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        # Parse the 3D file
        graphs = parse_file(sample["model_path"])
        # Find matching object
        graph: Optional[MeshArmatureGraph] = None
        for g in graphs:
            if not sample["object_name"] or g.name == sample["object_name"]:
                graph = g
                break
        if graph is None:
            graph = graphs[0]

        # Subsample vertices if too many
        verts = graph.vertices
        if verts.shape[0] > self.max_vertices:
            indices = np.random.choice(verts.shape[0], self.max_vertices, replace=False)
            indices.sort()
            verts = verts[indices]
            if graph.normals is not None:
                normals = graph.normals[indices]
            else:
                normals = np.zeros_like(verts)
        else:
            normals = graph.normals if graph.normals is not None else np.zeros_like(verts)

        # Build mesh edge index
        mesh_edges = graph.mesh_edges()  # (E, 2)
        # Build skeleton edge index
        skel_edges = graph.skeleton_edges()  # (E, 2)

        # Target pose: convert bone_transforms dict → (num_bones, 4, 4) tensor
        target_matrices = np.stack([
            np.eye(4, dtype=np.float32) for _ in range(graph.num_bones)
        ])
        bone_name_to_idx = {b.name: i for i, b in enumerate(graph.bones)}
        for bone_name, matrix in sample["bone_transforms"].items():
            if bone_name in bone_name_to_idx:
                target_matrices[bone_name_to_idx[bone_name]] = np.array(
                    matrix, dtype=np.float32
                )

        # Convert rotation part to 6D representation for smooth loss
        target_rot_6d = matrix_to_rotation_6d(
            torch.tensor(target_matrices[:, :3, :3])
        )  # (num_bones, 6)
        target_positions = torch.tensor(
            target_matrices[:, :3, 3], dtype=torch.float32
        )  # (num_bones, 3)

        return {
            "vertices": torch.tensor(verts, dtype=torch.float32),
            "normals": torch.tensor(normals, dtype=torch.float32),
            "mesh_edges": torch.tensor(mesh_edges, dtype=torch.long).t().contiguous(),
            "skeleton_edges": torch.tensor(skel_edges, dtype=torch.long).t().contiguous(),
            "bone_positions": torch.tensor(graph.bone_positions(), dtype=torch.float32),
            "bone_rest_matrices": torch.tensor(graph.bone_rest_matrices(), dtype=torch.float32),
            "skin_weights": torch.tensor(
                graph.skin_weights if graph.skin_weights is not None
                else np.zeros((verts.shape[0], graph.num_bones), dtype=np.float32),
                dtype=torch.float32,
            ),
            "description": sample["description"],
            "target_rot_6d": target_rot_6d,
            "target_positions": target_positions,
            "num_bones": graph.num_bones,
            "object_name": graph.name,
        }
