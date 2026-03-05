"""Inference module: load a 3D model, pose it with text prompts, export result."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import trimesh

from ..data.parsers import parse_file
from ..data.representation import MeshArmatureGraph
from ..models.mesh_pose_model import MeshPoseModel
from ..utils.deformation import deform_mesh
from ..utils.rotation import rotation_6d_to_matrix

logger = logging.getLogger(__name__)


class MeshPoser:
    """High-level API: load model, pose from text, export."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        config = checkpoint["config"]

        self.model = MeshPoseModel(config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # Cache for structure encoding (reuse across multiple prompts)
        self._cached_graph: MeshArmatureGraph | None = None
        self._cached_bone_features: torch.Tensor | None = None

    def load_mesh(self, path: str | Path, object_name: str = "") -> MeshArmatureGraph:
        """Parse and cache a 3D file's structure."""
        graphs = parse_file(path)
        graph = graphs[0]
        if object_name:
            for g in graphs:
                if g.name == object_name:
                    graph = g
                    break

        # Pre-compute structure encoding
        with torch.no_grad():
            dev = self.device
            normals = graph.normals if graph.normals is not None else np.zeros_like(graph.vertices)
            mesh_edges = graph.mesh_edges()
            skel_edges = graph.skeleton_edges()

            bone_features, global_feature = self.model.encode_structure(
                vertices=torch.tensor(graph.vertices, dtype=torch.float32).to(dev),
                normals=torch.tensor(normals, dtype=torch.float32).to(dev),
                mesh_edges=torch.tensor(mesh_edges, dtype=torch.long).t().contiguous().to(dev),
                bone_positions=torch.tensor(graph.bone_positions(), dtype=torch.float32).to(dev),
                bone_rest_matrices=torch.tensor(graph.bone_rest_matrices(), dtype=torch.float32).to(dev),
                skeleton_edges=torch.tensor(skel_edges, dtype=torch.long).t().contiguous().to(dev),
                skin_weights=torch.tensor(
                    graph.skin_weights if graph.skin_weights is not None
                    else np.zeros((graph.num_vertices, graph.num_bones), dtype=np.float32),
                    dtype=torch.float32,
                ).to(dev),
            )

        self._cached_graph = graph
        self._cached_bone_features = bone_features
        logger.info(f"Loaded {graph.name}: {graph.num_vertices} verts, {graph.num_bones} bones")
        return graph

    @torch.no_grad()
    def pose(self, description: str) -> dict:
        """Generate bone transforms from a text prompt.

        Returns dict with:
            rot_matrices: (num_bones, 3, 3) np array
            positions: (num_bones, 3) np array
            bone_names: list of bone names
        """
        if self._cached_bone_features is None:
            raise RuntimeError("Call load_mesh() first")

        pose_pred = self.model.predict_pose(self._cached_bone_features, description)

        return {
            "rot_matrices": pose_pred["rot_matrix"].cpu().numpy(),
            "positions": pose_pred["position"].cpu().numpy(),
            "bone_names": [b.name for b in self._cached_graph.bones],
        }

    def pose_and_deform(
        self,
        description: str,
        method: str = "blended",
        dqs_factor: float = 0.7,
        corrective_iterations: int = 2,
    ) -> trimesh.Trimesh:
        """Pose the mesh and return deformed geometry.

        Args:
            description: Text prompt describing the desired pose.
            method: Skinning method - "lbs" (fast, may crease), "dqs"
                (volume-preserving), or "blended" (best quality, default).
            dqs_factor: Blend factor for "blended" method (0=LBS, 1=DQS).
            corrective_iterations: Post-deformation smoothing passes to fix
                remaining crease artifacts (0 to disable).
        """
        pose_data = self.pose(description)
        graph = self._cached_graph

        rot_matrices = pose_data["rot_matrices"]  # (B, 3, 3)
        positions = pose_data["positions"]          # (B, 3)

        # Build pose transforms
        num_bones = len(graph.bones)
        pose_transforms = np.eye(4, dtype=np.float32)[None].repeat(num_bones, axis=0)
        pose_transforms[:, :3, :3] = rot_matrices
        pose_transforms[:, :3, 3] = positions

        weights = graph.skin_weights if graph.skin_weights is not None else np.zeros(
            (graph.num_vertices, num_bones), dtype=np.float32
        )

        # Use the full deformation pipeline: DQS blend + corrective smoothing
        deformed = deform_mesh(
            vertices=graph.vertices,
            faces=graph.faces,
            skin_weights=weights,
            bone_transforms=pose_transforms,
            rest_matrices=graph.bone_rest_matrices(),
            method=method,
            dqs_factor=dqs_factor,
            corrective_iterations=corrective_iterations,
        )

        return trimesh.Trimesh(
            vertices=deformed,
            faces=graph.faces,
            vertex_normals=graph.normals,
            process=False,
        )

    def export(
        self,
        description: str,
        output_path: str | Path,
        format: str = "glb",
    ) -> Path:
        """Pose a mesh and export to file."""
        mesh = self.pose_and_deform(description)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format in ("glb", "gltf"):
            mesh.export(str(output_path), file_type=format)
        elif format == "obj":
            mesh.export(str(output_path), file_type="obj")
        elif format == "stl":
            mesh.export(str(output_path), file_type="stl")
        else:
            mesh.export(str(output_path))

        logger.info(f"Exported posed mesh to {output_path}")
        return output_path
