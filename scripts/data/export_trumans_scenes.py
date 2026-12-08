"""Export registered moving-object meshes from the official TRUMANS scenes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

def export_scene(binding_path, output):
    import bpy

    binding = json.loads(binding_path)
    output.mkdir(parents=True, exist_ok=True)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    y_up = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    names = binding.get("objects")
    if not names:
        names = sorted(obj.name for obj in bpy.data.objects if obj.type == "MESH")
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH":
            raise ValueError(f'{binding["scene"]} has no original mesh named {name}')
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", vertices)
            faces = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", faces)
            world = y_up @ np.asarray(evaluated.matrix_world)[:3, :3] @ y_up.T
            scale = np.linalg.norm(world, axis=0)
            rotation = world / scale
            if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-5):
                raise ValueError(f"{name} has a sheared source mesh")
            points = (vertices.reshape(-1, 3) @ y_up.T) * scale
            np.savez_compressed(output / f"{name}.npz", vertices=points, faces=faces.reshape(-1, 3))
        finally:
            evaluated.to_mesh_clear()


def discover_scenes(source_root, metadata_root=None):
    import re
    from collections import defaultdict
    from common import read_jsonl

    blend_root = source_root / "Recordings_blend"
    if not blend_root.is_dir():
        raise FileNotFoundError(f"Expected official TRUMANS Recordings_blend directory under {source_root}")
    objects_by_scene = defaultdict(set)
    pose_root = source_root / "Object_all" / "Object_pose"
    records_path = (metadata_root / "records.jsonl") if metadata_root is not None else None
    if records_path is not None and records_path.is_file() and pose_root.is_dir():
        seen_pose = set()
        for row in read_jsonl(records_path):
            pose_name = re.sub(r"_augment\d+$", "", row["recording"])
            key = (row["scene"], pose_name)
            if key in seen_pose:
                continue
            seen_pose.add(key)
            pose_file = pose_root / f"{pose_name}.npy"
            if pose_file.is_file():
                objects_by_scene[row["scene"]].update(np.load(pose_file, allow_pickle=True).item().keys())
    bindings = []
    for blend in sorted(blend_root.rglob("*.blend")):
        folder = blend.parent.name if blend.parent != blend_root else blend.stem
        scene_id = folder.replace(" - \u526f\u672c", "-copy")
        bindings.append({
            "scene": scene_id,
            "recording": blend.relative_to(source_root).as_posix(),
            "objects": sorted(objects_by_scene.get(scene_id, ())),
        })
    return bindings


def main():
    from common import RELEASE, read_jsonl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Official extracted Data_release directory")
    parser.add_argument("--metadata", type=Path, default=RELEASE / "trumans", help="Optional FMS metadata directory")
    parser.add_argument("--output", type=Path, required=True, help="Local output directory for registered meshes")
    parser.add_argument("--blender", default="blender", help="Blender executable")
    parser.add_argument("--scene", help="Export one original scene ID")
    args = parser.parse_args()
    source_index = args.metadata / "scene_sources.jsonl"
    bindings = read_jsonl(source_index) if source_index.is_file() else discover_scenes(args.source, args.metadata)
    if args.scene:
        bindings = [row for row in bindings if row["scene"] == args.scene]
    if not bindings:
        raise ValueError("No matching TRUMANS scenes")
    for row in bindings:
        source = (args.source / row["recording"]).resolve(strict=True)
        destination = args.output.resolve() / row["scene"]
        subprocess.run([
            args.blender, "--background", "--factory-startup", str(source), "--python-exit-code", "1",
            "--python", str(Path(__file__).resolve()), "--", json.dumps(row), str(destination),
        ], check=True)


if __name__ == "__main__":
    if "--" in sys.argv:
        binding, directory = sys.argv[sys.argv.index("--") + 1:]
        export_scene(binding, Path(directory))
    else:
        main()
