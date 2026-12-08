"""Rebuild SAMP body motion and bind the annotated action segments."""

from collections import defaultdict
from pathlib import Path
import pickle
from zipfile import ZipFile

import numpy as np

from common import humanml_replay, parser_for, read_jsonl, save_motion, write_manifest
from motion import forward_kinematics, load_rest, rotations_from_angles
from prepare_hml import encode_global268


PKL_TO_Y_UP = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float32)


def convert_motion(data, rest, parents, registration):
    if data["mocap_framerate"] != 120:
        raise ValueError(f'{registration["id"]} is outside the expected SAMP source clock')
    angles = np.asarray(data["pose_est_fullposes"][::4, :66]).reshape(-1, 22, 3)
    roots = np.asarray(data["pose_est_trans"][::4] @ PKL_TO_Y_UP.T, dtype=np.float32)
    if len(angles) != registration["frames"] or len(angles) != len(roots):
        raise ValueError(f'{registration["id"]} has an unexpected SAMP duration')
    rotations = rotations_from_angles(angles)
    rotations[:, 0] = PKL_TO_Y_UP @ rotations[:, 0]
    rotations = rotations.astype(np.float32)
    # The SAMP FBX skeleton has fixed rest joint offsets and represents the pelvis.
    joints = forward_kinematics(rotations, np.zeros_like(roots), rest, parents).astype(np.float32)
    roots += np.asarray(registration["pelvis_offset_yup"], dtype=np.float32)
    joints += (roots - joints[:, 0])[:, None]
    return encode_global268(joints, rotations)


def prepare_scene(mesh_path, output, name):
    import trimesh

    with np.load(mesh_path, allow_pickle=False) as mesh:
        vertices = np.asarray(mesh["vertices"], dtype=np.float64)
        faces = mesh["faces"]
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    spacing = 0.02
    voxels = trimesh.Trimesh(vertices, faces, process=False).voxelized(spacing).fill()
    if not np.allclose(voxels.transform[:3, :3], np.eye(3) * spacing, rtol=0, atol=1e-12):
        raise ValueError(f"Unexpected voxel axes for {name}")
    occupancy = np.asarray(voxels.matrix, dtype=bool)
    lower = voxels.transform[:3, 3] - spacing / 2
    bounds = np.stack((lower, lower + np.array(occupancy.shape) * spacing))
    relative = Path("scenes") / f"{name}.npz"
    (output / relative.parent).mkdir(exist_ok=True)
    np.savez_compressed(output / relative, occupancy=occupancy, bounds=bounds, outside_occupied=False)
    return {"scene": relative.as_posix(), "goal": center.tolist()}


def pelvis_trajectory(motion, start, end, prefix):
    first = start + prefix
    last = min(end, start + 300) - 1
    frames = list(range(first, last + 1, 3))
    if not frames:
        raise ValueError("A registered SAMP query must extend beyond its observed prefix")
    if frames[-1] != last:
        frames.append(last)
    return [dict(frame=frame, position=motion[frame, :3].tolist()) for frame in frames]


def main():
    parser = parser_for("samp", "Original SAMP pkl.zip")
    parser.add_argument("--smplx", type=Path, required=True, help="Original male SMPL-X model")
    parser.add_argument("--scenes", type=Path, required=True, help="Y-up meshes from export_samp_scenes.py")
    parser.add_argument("--humanml-manifest", type=Path, help="Local HumanML3D manifest for generator replay")
    parser.add_argument("--tmr-split", type=Path, help="FMS evaluator split within the training recordings")
    parser.add_argument("--split", choices=("train", "val", "test"))
    args = parser.parse_args()
    rest, parents = load_rest(args.smplx, 22)
    registrations = read_jsonl(args.release / "recordings.jsonl")
    annotations = defaultdict(list)
    for row in read_jsonl(args.release / "annotations.jsonl"):
        if row["split"] != "excluded" and (args.split is None or row["split"] == args.split):
            annotations[row["motion_id"]].append(row)
    queries = defaultdict(list)
    for row in read_jsonl(args.release / "test_queries.jsonl"):
        queries[row["segment_id"]].append(row)
    args.output.mkdir(parents=True)
    result = []
    evaluator = []
    tmr_split = {row["id"]: row["split"] for row in read_jsonl(args.tmr_split)} if args.tmr_split else {}
    with ZipFile(args.source) as zip_file:
        paths = {Path(name).stem.removesuffix("_stageII"): name for name in zip_file.namelist()
                 if name.endswith(".pkl")}
        for record in registrations:
            identifier = record["id"]
            if identifier not in annotations:
                continue
            data = pickle.loads(zip_file.read(paths[identifier]), encoding="latin1")
            motion = convert_motion(data, rest, parents, record)
            output = save_motion(args.output, "motions", identifier, motion)
            mesh = args.scenes / f"{identifier}.npz"
            scene_fields = prepare_scene(mesh, args.output, identifier) if "scene_source" in record else {}
            for annotation in annotations[identifier]:
                start, end = (annotation[key] for key in ("start_frame", "end_frame"))
                if not 0 <= start < end <= len(motion):
                    raise ValueError(f'{annotation["id"]} is outside its source')
                captions = [caption["text"] for caption in annotation["captions"]]
                entry = dict(id=annotation["id"], split=annotation["split"], start=start, end=end,
                             captions=captions, motion=output, **scene_fields)
                if annotation["id"] in tmr_split:
                    evaluator.append({**entry, "split": tmr_split[annotation["id"]]})
                if annotation["split"] == "test":
                    selected = sorted(queries[annotation["id"]], key=lambda row: row["caption_index"])
                    if not selected:
                        if end - start >= 60:
                            raise ValueError(f'Missing query registration for {annotation["id"]}')
                        continue
                    registration = selected[0]
                    if ([row["caption_index"] for row in selected] != list(range(len(captions))) or
                            any(row["prefix_frames30"] != registration["prefix_frames30"] for row in selected)):
                        raise ValueError(f'Inconsistent registered queries for {annotation["id"]}')
                    entry["pelvis_trajectory"] = pelvis_trajectory(
                        motion, start, end, registration["prefix_frames30"]
                    )
                result.append(entry)
    if args.humanml_manifest:
        result.extend(humanml_replay(args.humanml_manifest, args.output))
    if not result:
        raise ValueError("No eligible SAMP annotations")
    write_manifest(args.output, "samp", result)
    if tmr_split:
        if {row["id"] for row in evaluator} != tmr_split.keys():
            raise ValueError("The SAMP evaluator split must refer to the original training annotations")
        write_manifest(args.output, "samp", evaluator, name="tmr_manifest.json")
    else:
        train_rows = [row for row in result if row["split"] == "train" and row["end"] - row["start"] >= 60]
        if train_rows:
            rng = np.random.default_rng(1234)
            order = rng.permutation(len(train_rows))
            val_count = max(1, round(0.2 * len(train_rows)))
            val_idx = set(order[:val_count].tolist())
            auto_eval = [{**row, "split": "val" if i in val_idx else "train"} for i, row in enumerate(train_rows)]
            write_manifest(args.output, "samp", auto_eval, name="tmr_manifest.json")


if __name__ == "__main__":
    main()
