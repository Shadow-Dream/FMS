"""Rebuild SAMP body motion and bind the annotated action segments."""

from collections import defaultdict
from pathlib import Path
import pickle
from zipfile import ZipFile

import numpy as np

from common import parser_for, read_jsonl, save_motion, write_manifest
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


def main():
    parser = parser_for("samp", "Original SAMP pkl.zip")
    parser.add_argument("--smplx", type=Path, required=True, help="Original male SMPL-X model")
    parser.add_argument("--scenes", type=Path, help="Locally exported SAMP Y-up meshes from export_samp_scenes.py")
    args = parser.parse_args()
    rest, parents = load_rest(args.smplx, 22)
    registrations = read_jsonl(args.release / "recordings.jsonl")
    annotations = defaultdict(list)
    for row in read_jsonl(args.release / "annotations.jsonl"):
        annotations[row["motion_id"]].append(row)
    args.output.mkdir(parents=True)
    result = []
    with ZipFile(args.source) as zip_file:
        paths = {Path(name).stem.removesuffix("_stageII"): name for name in zip_file.namelist()
                 if name.endswith(".pkl")}
        for record in registrations:
            identifier = record["id"]
            data = pickle.loads(zip_file.read(paths[identifier]), encoding="latin1")
            motion = convert_motion(data, rest, parents, record)
            output = save_motion(args.output, "motions", identifier, motion)
            scene_fields = {}
            if "scene_source" in record:
                scene_fields = {key: record[key] for key in ("scene_source", "object_type")}
                if args.scenes:
                    path = args.scenes / f"{identifier}.npz"
                    with np.load(path, allow_pickle=False) as mesh:
                        vertices = mesh["vertices"]
                        center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
                    scene_fields.update(scene=str(path.resolve()), goal_world=center.tolist())
            for annotation in annotations[identifier]:
                if not 0 <= annotation["start_frame"] < annotation["end_frame"] <= len(motion):
                    raise ValueError(f'{annotation["id"]} is outside its source')
                result.append({**annotation, "motion": output, **scene_fields})
    queries = read_jsonl(args.release / "test_queries.jsonl")
    write_manifest(args.output, "samp", result, test_queries=queries)


if __name__ == "__main__":
    main()
