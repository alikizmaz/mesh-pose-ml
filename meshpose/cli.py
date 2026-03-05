"""CLI entry point for MeshPose ML."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def cmd_train(args):
    """Train the model."""
    from .training.trainer import Trainer

    config = load_config(args.config)
    if args.data_dir:
        config["data"]["data_dir"] = args.data_dir

    trainer = Trainer(config)
    trainer.train(checkpoint_dir=args.checkpoint_dir)


def cmd_pose(args):
    """Pose a 3D model from a text prompt."""
    from .inference.poser import MeshPoser

    poser = MeshPoser(args.checkpoint, device=args.device)
    poser.load_mesh(args.input, object_name=args.object_name)
    output = poser.export(
        description=args.prompt,
        output_path=args.output,
        format=args.format,
    )
    print(f"Posed mesh exported to: {output}")


def cmd_inspect(args):
    """Inspect a 3D file's mesh and armature structure."""
    from .data.parsers import parse_file

    graphs = parse_file(args.input, auto_repair_weights=False)
    for g in graphs:
        print(f"\nObject: {g.name}")
        print(f"  Vertices: {g.num_vertices}")
        print(f"  Faces: {g.num_faces}")
        print(f"  Bones: {g.num_bones}")
        if g.bones:
            print("  Skeleton:")
            for i, bone in enumerate(g.bones):
                parent = g.bones[bone.parent_index].name if bone.parent_index >= 0 else "ROOT"
                print(f"    [{i}] {bone.name} (parent: {parent})")
        if g.skin_weights is not None:
            nonzero = (g.skin_weights > 0).sum()
            print(f"  Skinning weights: {nonzero} non-zero entries")
        # Weight diagnostics
        diag = g.validate_weights()
        if diag.issues:
            print(f"  Weight issues:")
            for issue in diag.issues:
                print(f"    - {issue}")
        else:
            print(f"  Weights: healthy ({diag.avg_influences_per_vert:.1f} avg influences)")


def cmd_serve(args):
    """Launch the web UI."""
    from .web.app import create_app

    config = load_config(args.config) if args.config else None
    app = create_app(checkpoint_path=args.checkpoint, config=config)
    print(f"Starting MeshPose web UI at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        prog="meshpose",
        description="MeshPose ML: Learn 3D mesh/armature structure and pose via text prompts",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Train
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument(
        "--config", default="configs/default.yaml", help="Config YAML path"
    )
    train_parser.add_argument("--data-dir", help="Override data directory")
    train_parser.add_argument(
        "--checkpoint-dir", default="./checkpoints", help="Checkpoint output dir"
    )
    train_parser.set_defaults(func=cmd_train)

    # Pose
    pose_parser = subparsers.add_parser("pose", help="Pose a 3D model from text")
    pose_parser.add_argument("input", help="Input 3D file (.blend, .glb, .fbx)")
    pose_parser.add_argument("prompt", help="Pose description text")
    pose_parser.add_argument("-o", "--output", required=True, help="Output file path")
    pose_parser.add_argument(
        "--checkpoint", required=True, help="Model checkpoint path"
    )
    pose_parser.add_argument("--object-name", default="", help="Object name in file")
    pose_parser.add_argument("--format", default="glb", help="Output format")
    pose_parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    pose_parser.set_defaults(func=cmd_pose)

    # Inspect
    inspect_parser = subparsers.add_parser(
        "inspect", help="Inspect a 3D file's structure"
    )
    inspect_parser.add_argument("input", help="Input 3D file")
    inspect_parser.set_defaults(func=cmd_inspect)

    # Serve (web UI)
    serve_parser = subparsers.add_parser("serve", help="Launch the web UI")
    serve_parser.add_argument(
        "--checkpoint", default=None, help="Model checkpoint path (optional for inspect-only mode)"
    )
    serve_parser.add_argument("--config", default=None, help="Config YAML path")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    serve_parser.add_argument("--port", type=int, default=5000, help="Port number")
    serve_parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    serve_parser.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
