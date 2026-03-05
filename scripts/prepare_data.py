"""Helper script to prepare training data from Blender files with multiple poses.

Usage:
    blender --background --python scripts/prepare_data.py -- \
        --input-dir ./raw_models \
        --output-dir ./data

This script:
1. Opens each .blend file
2. Iterates through saved pose library / NLA tracks / shape keys
3. Exports each pose as a JSON entry with bone transforms
4. Copies the model file to data/models/
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

# Parse args after "--"
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--input-dir", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args(argv)

import bpy
import numpy as np

input_dir = Path(args.input_dir)
output_dir = Path(args.output_dir)
models_dir = output_dir / "models"
poses_dir = output_dir / "poses"
models_dir.mkdir(parents=True, exist_ok=True)
poses_dir.mkdir(parents=True, exist_ok=True)


def extract_poses_from_blend(blend_path: Path) -> dict:
    """Extract all poses from a .blend file."""
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))

    result = {
        "model_file": blend_path.name,
        "poses": [],
    }

    for obj in bpy.data.objects:
        if obj.type != "ARMATURE":
            continue

        result["object_name"] = obj.name
        armature = obj.data

        # Try pose library (Blender 3.x+)
        if hasattr(obj, "pose_library") and obj.pose_library:
            for marker in obj.pose_library.pose_markers:
                bpy.ops.poselib.apply_pose(pose_index=marker.frame)
                pose_data = {}
                for pbone in obj.pose.bones:
                    pose_data[pbone.name] = [
                        list(row) for row in pbone.matrix
                    ]
                result["poses"].append({
                    "description": marker.name,
                    "bone_transforms": pose_data,
                })

        # Try NLA strips as poses
        if obj.animation_data and obj.animation_data.nla_tracks:
            for track in obj.animation_data.nla_tracks:
                for strip in track.strips:
                    # Set to strip start frame
                    bpy.context.scene.frame_set(int(strip.frame_start))
                    bpy.context.view_layer.update()

                    pose_data = {}
                    for pbone in obj.pose.bones:
                        pose_data[pbone.name] = [
                            list(row) for row in pbone.matrix
                        ]
                    result["poses"].append({
                        "description": f"{track.name}_{strip.name}",
                        "bone_transforms": pose_data,
                    })

        # Try action keyframes
        if obj.animation_data and obj.animation_data.action:
            action = obj.animation_data.action
            # Sample at keyframe positions
            keyframes = set()
            for fcurve in action.fcurves:
                for kp in fcurve.keyframe_points:
                    keyframes.add(int(kp.co[0]))

            for frame in sorted(keyframes):
                bpy.context.scene.frame_set(frame)
                bpy.context.view_layer.update()

                pose_data = {}
                for pbone in obj.pose.bones:
                    pose_data[pbone.name] = [
                        list(row) for row in pbone.matrix
                    ]
                result["poses"].append({
                    "description": f"{action.name}_frame_{frame}",
                    "bone_transforms": pose_data,
                })

        break  # Use first armature

    return result


for blend_file in sorted(input_dir.glob("**/*.blend")):
    print(f"Processing: {blend_file}")
    try:
        data = extract_poses_from_blend(blend_file)
        if data["poses"]:
            # Copy model
            shutil.copy2(blend_file, models_dir / blend_file.name)
            # Save poses
            pose_file = poses_dir / f"{blend_file.stem}.json"
            with open(pose_file, "w") as f:
                json.dump(data, f, indent=2)
            print(f"  Extracted {len(data['poses'])} poses")
        else:
            print("  No poses found, skipping")
    except Exception as e:
        print(f"  Error: {e}")

print("Done!")
