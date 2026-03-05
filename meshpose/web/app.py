"""Flask web server for MeshPose interactive posing."""

from __future__ import annotations

import io
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

from ..data.parsers import parse_file
from ..data.representation import MeshArmatureGraph
from ..utils.deformation import deform_mesh

logger = logging.getLogger(__name__)

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
    static_folder=str(Path(__file__).parent / "static"),
)

# Global state
_state: dict = {
    "graph": None,
    "poser": None,
    "config": None,
}


def create_app(checkpoint_path: str | None = None, config: dict | None = None) -> Flask:
    """Create and configure the Flask app."""
    _state["config"] = config

    if checkpoint_path:
        from ..inference.poser import MeshPoser
        _state["poser"] = MeshPoser(checkpoint_path, device="cuda")

    return app


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_model():
    """Upload a 3D model file and parse its structure."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".blend", ".glb", ".gltf", ".fbx"):
        return jsonify({"error": f"Unsupported format: {suffix}"}), 400

    # Save to temp file and parse
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        graphs = parse_file(tmp_path, auto_repair_weights=True)
        if not graphs:
            return jsonify({"error": "No rigged objects found in file"}), 400

        graph = graphs[0]
        _state["graph"] = graph

        # Pre-compute structure encoding if model is loaded
        if _state["poser"]:
            _state["poser"].load_mesh(tmp_path)

        # Return mesh data for Three.js
        return jsonify({
            "name": graph.name,
            "vertices": graph.vertices.tolist(),
            "faces": graph.faces.tolist(),
            "normals": (graph.normals.tolist() if graph.normals is not None
                       else np.zeros_like(graph.vertices).tolist()),
            "bones": [
                {
                    "name": b.name,
                    "head": b.head.tolist(),
                    "tail": b.tail.tolist(),
                    "parent_index": b.parent_index,
                }
                for b in graph.bones
            ],
            "weight_diagnostics": _format_diagnostics(graph.validate_weights()),
        })
    except Exception as e:
        logger.exception("Error parsing file")
        return jsonify({"error": str(e)}), 500


@app.route("/api/pose", methods=["POST"])
def generate_pose():
    """Generate a pose from a text prompt."""
    data = request.get_json()
    prompt = data.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "Empty prompt"}), 400

    graph = _state.get("graph")
    poser = _state.get("poser")

    if graph is None:
        return jsonify({"error": "No model loaded. Upload a model first."}), 400

    if poser is None:
        return jsonify({"error": "No ML checkpoint loaded. Start server with --checkpoint."}), 400

    try:
        method = data.get("method", "blended")
        dqs_factor = float(data.get("dqs_factor", 0.7))
        corrective = int(data.get("corrective_iterations", 2))

        # Get bone transforms from model
        pose_data = poser.pose(prompt)
        rot_matrices = pose_data["rot_matrices"]
        positions = pose_data["positions"]

        num_bones = len(graph.bones)
        pose_transforms = np.eye(4, dtype=np.float32)[None].repeat(num_bones, axis=0)
        pose_transforms[:, :3, :3] = rot_matrices
        pose_transforms[:, :3, 3] = positions

        weights = graph.skin_weights if graph.skin_weights is not None else np.zeros(
            (graph.num_vertices, num_bones), dtype=np.float32
        )

        deformed = deform_mesh(
            vertices=graph.vertices,
            faces=graph.faces,
            skin_weights=weights,
            bone_transforms=pose_transforms,
            rest_matrices=graph.bone_rest_matrices(),
            method=method,
            dqs_factor=dqs_factor,
            corrective_iterations=corrective,
        )

        return jsonify({
            "vertices": deformed.tolist(),
            "bone_transforms": [
                {
                    "name": name,
                    "rotation": rot_matrices[i].tolist(),
                    "position": positions[i].tolist(),
                }
                for i, name in enumerate(pose_data["bone_names"])
            ],
        })
    except Exception as e:
        logger.exception("Error generating pose")
        return jsonify({"error": str(e)}), 500


@app.route("/api/export", methods=["POST"])
def export_model():
    """Export the currently posed model."""
    import trimesh

    data = request.get_json()
    format = data.get("format", "glb")
    vertices = data.get("vertices")

    graph = _state.get("graph")
    if graph is None:
        return jsonify({"error": "No model loaded"}), 400

    verts = np.array(vertices, dtype=np.float32) if vertices else graph.vertices
    mesh = trimesh.Trimesh(
        vertices=verts,
        faces=graph.faces,
        process=False,
    )

    buf = io.BytesIO()
    mesh.export(buf, file_type=format)
    buf.seek(0)

    mime_types = {
        "glb": "model/gltf-binary",
        "gltf": "model/gltf+json",
        "obj": "text/plain",
        "stl": "application/octet-stream",
    }

    return send_file(
        buf,
        mimetype=mime_types.get(format, "application/octet-stream"),
        as_attachment=True,
        download_name=f"posed_model.{format}",
    )


@app.route("/api/weights/inspect", methods=["GET"])
def inspect_weights():
    """Return detailed weight map diagnostics for the current model."""
    graph = _state.get("graph")
    if graph is None:
        return jsonify({"error": "No model loaded"}), 400

    diag = graph.validate_weights()
    return jsonify(_format_diagnostics(diag))


@app.route("/api/weights/repair", methods=["POST"])
def repair_weights():
    """Re-run weight repair with custom parameters."""
    graph = _state.get("graph")
    if graph is None:
        return jsonify({"error": "No model loaded"}), 400

    data = request.get_json() or {}
    max_inf = int(data.get("max_influences", 4))
    smooth_iter = int(data.get("smooth_iterations", 2))
    smooth_fac = float(data.get("smooth_factor", 0.3))

    before = graph.validate_weights()
    graph.repair_weights(
        max_influences=max_inf,
        smooth_iterations=smooth_iter,
        smooth_factor=smooth_fac,
    )
    after = graph.validate_weights()

    return jsonify({
        "before": _format_diagnostics(before),
        "after": _format_diagnostics(after),
    })


def _format_diagnostics(diag) -> dict:
    return {
        "num_vertices": diag.num_vertices,
        "num_bones": diag.num_bones,
        "unnormalized_count": diag.unnormalized_count,
        "unweighted_count": diag.unweighted_count,
        "max_influences": diag.max_influences_per_vert,
        "avg_influences": round(diag.avg_influences_per_vert, 2),
        "hard_edge_count": diag.hard_edge_count,
        "max_weight_gradient": round(diag.max_weight_gradient, 4),
        "issues": diag.issues,
        "healthy": len(diag.issues) == 0,
    }
