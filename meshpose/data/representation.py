"""Unified representation for mesh + armature data."""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np


@dataclasses.dataclass
class Bone:
    """Single bone in an armature."""

    name: str
    head: np.ndarray  # (3,) world-space position
    tail: np.ndarray  # (3,) world-space position
    parent_index: int  # -1 if root
    rest_matrix: np.ndarray  # (4, 4) rest pose transform
    pose_matrix: Optional[np.ndarray] = None  # (4, 4) current pose transform
    vertex_weights: Optional[np.ndarray] = None  # (num_verts,) weight for this bone


@dataclasses.dataclass
class MeshArmatureGraph:
    """Unified mesh + skeleton representation.

    Combines mesh topology with armature hierarchy into a single
    structure suitable for graph neural network processing.
    """

    # Mesh data
    vertices: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 3) triangle indices
    normals: Optional[np.ndarray] = None  # (V, 3)

    # Skeleton data
    bones: list[Bone] = dataclasses.field(default_factory=list)

    # Skinning weights: sparse (V, num_bones) — which bones influence which verts
    skin_weights: Optional[np.ndarray] = None

    # Metadata
    name: str = ""
    source_format: str = ""
    source_path: str = ""

    @property
    def num_vertices(self) -> int:
        return self.vertices.shape[0]

    @property
    def num_faces(self) -> int:
        return self.faces.shape[0]

    @property
    def num_bones(self) -> int:
        return len(self.bones)

    def mesh_edges(self) -> np.ndarray:
        """Extract unique edges from face list. Returns (E, 2) array."""
        edges = set()
        for face in self.faces:
            for i in range(3):
                e = tuple(sorted((face[i], face[(i + 1) % 3])))
                edges.add(e)
        return np.array(sorted(edges), dtype=np.int64)

    def skeleton_edges(self) -> np.ndarray:
        """Extract parent-child edges from bone hierarchy. Returns (E, 2) array."""
        edges = []
        for i, bone in enumerate(self.bones):
            if bone.parent_index >= 0:
                edges.append((bone.parent_index, i))
        return np.array(edges, dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64)

    def bone_positions(self) -> np.ndarray:
        """Get bone head positions. Returns (num_bones, 3)."""
        return np.stack([b.head for b in self.bones]) if self.bones else np.zeros((0, 3))

    def bone_rest_matrices(self) -> np.ndarray:
        """Get rest-pose transforms. Returns (num_bones, 4, 4)."""
        return np.stack([b.rest_matrix for b in self.bones]) if self.bones else np.zeros((0, 4, 4))

    def bone_pose_matrices(self) -> Optional[np.ndarray]:
        """Get current pose transforms if available. Returns (num_bones, 4, 4)."""
        if not self.bones or self.bones[0].pose_matrix is None:
            return None
        return np.stack([b.pose_matrix for b in self.bones])

    def validate_weights(self) -> "WeightMapDiagnostics":
        """Run weight map diagnostics. Returns issues report."""
        from ..utils.skinning import validate_weights
        if self.skin_weights is None:
            from ..utils.skinning import WeightMapDiagnostics
            return WeightMapDiagnostics(
                num_vertices=self.num_vertices, num_bones=self.num_bones,
                unnormalized_count=0, unweighted_count=self.num_vertices,
                max_influences_per_vert=0, avg_influences_per_vert=0.0,
                hard_edge_count=0, max_weight_gradient=0.0,
                issues=["No skin weights present"],
            )
        return validate_weights(self.skin_weights, self.faces)

    def repair_weights(
        self,
        max_influences: int = 4,
        smooth_iterations: int = 2,
        smooth_factor: float = 0.3,
    ) -> "WeightMapDiagnostics":
        """Repair weight map in-place. Returns diagnostics after repair."""
        from ..utils.skinning import repair_weight_map
        if self.skin_weights is None:
            self.skin_weights = np.zeros(
                (self.num_vertices, self.num_bones), dtype=np.float32
            )
        repaired, before, after = repair_weight_map(
            self.skin_weights,
            self.vertices,
            self.faces,
            self.bone_positions(),
            max_influences=max_influences,
            smooth_iterations=smooth_iterations,
            smooth_factor=smooth_factor,
        )
        self.skin_weights = repaired
        return after
