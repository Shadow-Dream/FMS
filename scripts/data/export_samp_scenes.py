"""Export the referenced SAMP meshes in the FMS Y-up world using Blender."""

import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np


UNITY_TO_BLENDER = Matrix(
    (
        (-1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
)


OBJ_IMPORT_TO_BLENDER = Matrix(
    (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
)


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)


def unity_matrix(position, rotation, scale) -> Matrix:
    translation = Matrix.Translation(Vector(position))
    quaternion = Quaternion((rotation[3], rotation[0], rotation[1], rotation[2]))
    rotation_matrix = quaternion.to_matrix().to_4x4()
    scale_matrix = Matrix.Diagonal(Vector((scale[0], scale[1], scale[2], 1.0)))
    in_unity = translation @ rotation_matrix @ scale_matrix
    return UNITY_TO_BLENDER @ in_unity @ UNITY_TO_BLENDER.inverted()


def import_object(path: Path, spec: dict) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    is_obj = path.suffix.lower() == ".obj"
    if is_obj:
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(
                filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y"
            )
        else:  # Blender <= 3.x
            bpy.ops.import_scene.obj(filepath=str(path), axis_forward="-Z", axis_up="Y")
    elif path.suffix.lower() == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), use_anim=False)
    else:
        raise RuntimeError(f"unsupported object mesh format: {path.suffix}")
    imported = list(set(bpy.data.objects) - before)
    if not any(obj.type == "MESH" for obj in imported):
        raise RuntimeError(f"interaction object contains no mesh: {path}")

    root = bpy.data.objects.new("SAMP_InteractionObject", None)
    bpy.context.scene.collection.objects.link(root)
    top_level = [obj for obj in imported if obj.parent not in imported]
    for obj in top_level:
        world = obj.matrix_world.copy()
        obj.parent = root
        obj.matrix_world = world
    # Unity's OBJ ModelImporter already performs the handedness conversion on
    # model vertices.  Blender's OBJ importer produces the equivalent coordinates
    # for these SAMP assets, so no extra x reflection is applied by default.  The
    # manifest flag remains available for independently supplied OBJ assets.
    raw_axis_correction = (
        UNITY_TO_BLENDER @ OBJ_IMPORT_TO_BLENDER.inverted()
        if is_obj and spec.get("reflect_obj_x", False)
        else Matrix.Identity(4)
    )
    root.matrix_world = unity_matrix(
        spec["position"], spec["rotation"], spec["scale"]
    ) @ unity_matrix(
        spec.get("nested_position", [0.0, 0.0, 0.0]),
        spec.get("nested_rotation", [0.0, 0.0, 0.0, 1.0]),
        spec.get("nested_scale", [1.0, 1.0, 1.0]),
    ) @ unity_matrix(
        spec["model_position"], spec["model_rotation"], spec["model_scale"]
    ) @ raw_axis_correction
    for obj in imported:
        if obj.type == "MESH":
            obj.color = (0.94, 0.48, 0.12, 1.0)
    return imported + [root]


def mesh_arrays(obj: bpy.types.Object, camera_inverse: Matrix):
    import numpy as np

    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", vertices)
        vertices = vertices.reshape(-1, 3)
        homogeneous = np.ones((len(vertices), 4), dtype=np.float32)
        homogeneous[:, :3] = vertices
        transform = np.asarray(camera_inverse @ evaluated.matrix_world, dtype=np.float32)
        camera_vertices = (transform @ homogeneous.T).T[:, :3]
        mesh.calc_loop_triangles()
        faces = np.asarray(
            [tuple(triangle.vertices) for triangle in mesh.loop_triangles], dtype=np.int32
        )
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise RuntimeError(f"cannot triangulate mesh: {obj.name}")
        return camera_vertices, faces
    finally:
        evaluated.to_mesh_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="SAMP Unity project repository")
    parser.add_argument("--bindings", type=Path, required=True, help="Output from read_samp_scenes.py")
    parser.add_argument("--output", type=Path, required=True, help="New directory for locally rebuilt scene meshes")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    models = args.source / "Assets" / "Palette" / "PSObjects" / "models"
    args.output.mkdir(parents=True)
    bindings = json.loads(args.bindings.read_text(encoding="utf-8"))
    z_to_y = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
    for recording, spec in bindings.items():
        clear_scene()
        bpy.data.orphans_purge(do_recursive=True)
        objects = import_object(models / spec["mesh_file"], spec)
        vertices = []
        triangles = []
        offset = 0
        for obj in objects:
            if obj.type == "MESH":
                xyz, faces = mesh_arrays(obj, Matrix.Identity(4))
                vertices.append(xyz @ z_to_y.T)
                triangles.append(faces + offset)
                offset += len(xyz)
        np.savez_compressed(args.output / f"{recording}.npz",
                            vertices=np.concatenate(vertices), faces=np.concatenate(triangles))
    print(f"Exported {len(bindings)} original SAMP scenes to {args.output}")


if __name__ == "__main__":
    main()
