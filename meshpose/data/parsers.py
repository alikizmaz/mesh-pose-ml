"""Parsers for 3D file formats → MeshArmatureGraph.

Supports: .blend (via bpy), .gltf/.glb (via pygltflib+trimesh), .fbx (via bpy).
"""

from __future__ import annotations

import abc
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

from .representation import Bone, MeshArmatureGraph

logger = logging.getLogger(__name__)


class BaseParser(abc.ABC):
    """Abstract parser interface."""

    @abc.abstractmethod
    def parse(self, path: Path) -> list[MeshArmatureGraph]:
        """Parse a file and return one MeshArmatureGraph per rigged object."""

    @staticmethod
    def _triangulate(faces: np.ndarray) -> np.ndarray:
        """Convert n-gon faces to triangles via fan triangulation."""
        triangles = []
        for face in faces:
            for i in range(1, len(face) - 1):
                triangles.append([face[0], face[i], face[i + 1]])
        return np.array(triangles, dtype=np.int64)


class BlendParser(BaseParser):
    """Parse Blender .blend files using bpy."""

    def parse(self, path: Path) -> list[MeshArmatureGraph]:
        try:
            import bpy
        except ImportError:
            raise ImportError(
                "bpy is required for .blend files. "
                "Install via: pip install bpy"
            )

        bpy.ops.wm.open_mainfile(filepath=str(path))
        results = []

        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue

            armature_obj = None
            for mod in obj.modifiers:
                if mod.type == "ARMATURE" and mod.object:
                    armature_obj = mod.object
                    break

            if armature_obj is None:
                continue

            # Extract mesh
            depsgraph = bpy.context.evaluated_depsgraph_get()
            eval_obj = obj.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()
            mesh.calc_loop_triangles()

            vertices = np.array([v.co[:] for v in mesh.vertices], dtype=np.float32)
            normals = np.array([v.normal[:] for v in mesh.vertices], dtype=np.float32)
            faces = np.array(
                [[lt.vertices[i] for i in range(3)] for lt in mesh.loop_triangles],
                dtype=np.int64,
            )

            # Extract armature
            armature = armature_obj.data
            bone_name_to_idx = {}
            bones = []

            for i, bone in enumerate(armature.bones):
                bone_name_to_idx[bone.name] = i
                parent_idx = bone_name_to_idx.get(bone.parent.name, -1) if bone.parent else -1
                bones.append(
                    Bone(
                        name=bone.name,
                        head=np.array(bone.head_local[:], dtype=np.float32),
                        tail=np.array(bone.tail_local[:], dtype=np.float32),
                        parent_index=parent_idx,
                        rest_matrix=np.array(bone.matrix_local, dtype=np.float32),
                    )
                )

            # Extract skinning weights
            num_verts = len(vertices)
            num_bones = len(bones)
            skin_weights = np.zeros((num_verts, num_bones), dtype=np.float32)

            vgroup_name_map = {vg.index: vg.name for vg in obj.vertex_groups}
            for vi, vert in enumerate(mesh.vertices):
                for g in vert.groups:
                    vg_name = vgroup_name_map.get(g.group)
                    if vg_name and vg_name in bone_name_to_idx:
                        skin_weights[vi, bone_name_to_idx[vg_name]] = g.weight

            # Extract current pose if available
            if armature_obj.pose:
                for bone_data in bones:
                    pose_bone = armature_obj.pose.bones.get(bone_data.name)
                    if pose_bone:
                        bone_data.pose_matrix = np.array(
                            pose_bone.matrix, dtype=np.float32
                        )

            eval_obj.to_mesh_clear()

            results.append(
                MeshArmatureGraph(
                    vertices=vertices,
                    faces=faces,
                    normals=normals,
                    bones=bones,
                    skin_weights=skin_weights,
                    name=obj.name,
                    source_format="blend",
                    source_path=str(path),
                )
            )

        return results


class GLTFParser(BaseParser):
    """Parse glTF/GLB files using trimesh + pygltflib."""

    def parse(self, path: Path) -> list[MeshArmatureGraph]:
        from pygltflib import GLTF2

        scene = trimesh.load(str(path), process=False)
        gltf = GLTF2().load(str(path))

        results = []

        # Build skin/joint data from glTF
        skins = gltf.skins or []
        nodes = gltf.nodes or []

        # Handle both single mesh and scene with multiple meshes
        meshes = {}
        if isinstance(scene, trimesh.Scene):
            meshes = {name: geom for name, geom in scene.geometry.items()
                      if isinstance(geom, trimesh.Trimesh)}
        elif isinstance(scene, trimesh.Trimesh):
            meshes = {"mesh_0": scene}

        for skin in skins:
            joint_indices = skin.joints or []
            bones = []
            bone_name_to_idx = {}

            for i, joint_idx in enumerate(joint_indices):
                node = nodes[joint_idx]
                bone_name_to_idx[node.name or f"bone_{i}"] = i

                # Compute bone position from node translation
                translation = np.array(
                    node.translation if node.translation else [0, 0, 0],
                    dtype=np.float32,
                )
                rest_matrix = np.eye(4, dtype=np.float32)
                rest_matrix[:3, 3] = translation

                # Determine parent
                parent_idx = -1
                for j, other_joint_idx in enumerate(joint_indices):
                    other_node = nodes[other_joint_idx]
                    if other_node.children and joint_idx in other_node.children:
                        parent_idx = j
                        break

                bones.append(
                    Bone(
                        name=node.name or f"bone_{i}",
                        head=translation,
                        tail=translation + np.array([0, 0.1, 0], dtype=np.float32),
                        parent_index=parent_idx,
                        rest_matrix=rest_matrix,
                    )
                )

            # Pair each mesh with the skeleton
            for mesh_name, mesh in meshes.items():
                vertices = np.array(mesh.vertices, dtype=np.float32)
                faces = np.array(mesh.faces, dtype=np.int64)
                normals = (
                    np.array(mesh.vertex_normals, dtype=np.float32)
                    if mesh.vertex_normals is not None
                    else None
                )

                results.append(
                    MeshArmatureGraph(
                        vertices=vertices,
                        faces=faces,
                        normals=normals,
                        bones=bones,
                        name=mesh_name,
                        source_format="gltf",
                        source_path=str(path),
                    )
                )

        return results


class FBXParser(BaseParser):
    """Parse FBX files using Blender's bpy (most reliable FBX parser)."""

    def parse(self, path: Path) -> list[MeshArmatureGraph]:
        try:
            import bpy
        except ImportError:
            raise ImportError("bpy is required for .fbx files. Install via: pip install bpy")

        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(path))

        # Delegate to BlendParser logic on the now-imported scene
        blend_parser = BlendParser()
        # The scene is in memory, reuse the same extraction logic
        results = []
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            armature_obj = None
            for mod in obj.modifiers:
                if mod.type == "ARMATURE" and mod.object:
                    armature_obj = mod.object
                    break
            if armature_obj is None:
                continue

            depsgraph = bpy.context.evaluated_depsgraph_get()
            eval_obj = obj.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()
            mesh.calc_loop_triangles()

            vertices = np.array([v.co[:] for v in mesh.vertices], dtype=np.float32)
            normals = np.array([v.normal[:] for v in mesh.vertices], dtype=np.float32)
            faces = np.array(
                [[lt.vertices[i] for i in range(3)] for lt in mesh.loop_triangles],
                dtype=np.int64,
            )

            armature = armature_obj.data
            bone_name_to_idx = {}
            bones = []
            for i, bone in enumerate(armature.bones):
                bone_name_to_idx[bone.name] = i
                parent_idx = bone_name_to_idx.get(bone.parent.name, -1) if bone.parent else -1
                bones.append(
                    Bone(
                        name=bone.name,
                        head=np.array(bone.head_local[:], dtype=np.float32),
                        tail=np.array(bone.tail_local[:], dtype=np.float32),
                        parent_index=parent_idx,
                        rest_matrix=np.array(bone.matrix_local, dtype=np.float32),
                    )
                )

            num_verts = len(vertices)
            num_bones = len(bones)
            skin_weights = np.zeros((num_verts, num_bones), dtype=np.float32)
            vgroup_name_map = {vg.index: vg.name for vg in obj.vertex_groups}
            for vi, vert in enumerate(mesh.vertices):
                for g in vert.groups:
                    vg_name = vgroup_name_map.get(g.group)
                    if vg_name and vg_name in bone_name_to_idx:
                        skin_weights[vi, bone_name_to_idx[vg_name]] = g.weight

            eval_obj.to_mesh_clear()
            results.append(
                MeshArmatureGraph(
                    vertices=vertices,
                    faces=faces,
                    normals=normals,
                    bones=bones,
                    skin_weights=skin_weights,
                    name=obj.name,
                    source_format="fbx",
                    source_path=str(path),
                )
            )

        return results


# Format registry
_PARSERS: dict[str, type[BaseParser]] = {
    ".blend": BlendParser,
    ".gltf": GLTFParser,
    ".glb": GLTFParser,
    ".fbx": FBXParser,
}


def parse_file(
    path: str | Path,
    auto_repair_weights: bool = True,
    max_influences: int = 4,
    smooth_iterations: int = 2,
    smooth_factor: float = 0.3,
) -> list[MeshArmatureGraph]:
    """Parse a 3D file and return all rigged objects as MeshArmatureGraphs.

    Args:
        path: Path to the 3D file.
        auto_repair_weights: If True, automatically validate and repair skin weights
            to prevent deformation artifacts (creases, tearing, collapsing).
        max_influences: Maximum bone influences per vertex (4 = standard for real-time).
        smooth_iterations: Laplacian smoothing passes for weight transitions.
        smooth_factor: Smoothing blend factor (0=none, 1=full neighbor average).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    parser_cls = _PARSERS.get(suffix)
    if parser_cls is None:
        raise ValueError(f"Unsupported format: {suffix}. Supported: {list(_PARSERS.keys())}")
    logger.info(f"Parsing {path} with {parser_cls.__name__}")
    graphs = parser_cls().parse(path)

    if auto_repair_weights:
        for graph in graphs:
            diag = graph.validate_weights()
            if diag.issues:
                logger.info(f"Repairing weights for '{graph.name}': {diag.issues}")
                graph.repair_weights(
                    max_influences=max_influences,
                    smooth_iterations=smooth_iterations,
                    smooth_factor=smooth_factor,
                )

    return graphs
