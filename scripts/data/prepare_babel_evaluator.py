"""Build the synchronized HumanML3D and BABEL position views for Pos10TMR."""

import argparse
import os
from pathlib import Path
import warnings

import joblib
import numpy as np
from scipy.spatial.transform import Rotation

from common import RELEASE, load_array, read_jsonl, write_manifest
from motion import PARENTS, global_rotations
from prepare_babel import retarget, sample_native, source_key
from prepare_hml import rotation_6d_rows_to_matrix
from prepare_pairs import Z_UP_TO_Y_UP


def native_humanml(source, identifier, frames):
    xyz = load_array(source / "new_joints" / f"{identifier}.npy")
    features = load_array(source / "new_joint_vecs" / f"{identifier}.npy")
    if len(xyz) != len(features):
        raise ValueError(f"HumanML3D positions and features have different clocks for {identifier}")
    angle = np.cumsum(features[:-1, 0], dtype=np.float32)[-1] if len(features) > 1 else 0.
    heading = Rotation.from_rotvec([0., -2 * angle, 0.])
    step = heading.apply(features[-1, 193:259].reshape(22, 3)).astype(np.float32)
    extended = np.concatenate((xyz, (xyz[-1] + step)[None]))
    available = min(frames, 1 + (3 * (len(extended) - 1)) // 2)
    return sample_native(extended, 0, available)


def fixed_body(xyz, rotations, offsets):
    world = global_rotations(rotations)
    lengths = np.linalg.norm(offsets, axis=-1)
    bones = xyz - xyz[:, PARENTS]
    legs = [4, 5, 7, 8]
    original = np.linalg.norm(bones[:, legs], axis=-1).sum(axis=-1)
    if (original <= 1e-4).any():
        raise ValueError("A body projection needs nonzero source leg lengths")
    result = xyz.copy()
    result[:, 0, 1] *= lengths[legs].sum() / original
    for joint, parent in enumerate(PARENTS[1:], 1):
        rigid = world[:, parent] @ offsets[joint]
        if joint in (1, 2):
            direction = rigid
        else:
            edge = bones[:, joint]
            norm = np.linalg.norm(edge, axis=-1, keepdims=True)
            direction = np.where(norm > 1e-8, edge / norm.clip(1e-8) * lengths[joint], rigid)
        result[:, joint] = result[:, parent] + direction
    result[..., 1] += np.maximum(0., -result[..., 1].min(axis=-1))[:, None]
    return result.astype(np.float32)


def fitted_humanml(motion, offsets):
    xyz = np.array(motion[:, :66].reshape(-1, 22, 3), copy=True)
    rotations = rotation_6d_rows_to_matrix(motion[:, 132:264].reshape(-1, 22, 6)).astype(np.float32)
    result = np.empty_like(xyz)
    t = np.arange(6, dtype=np.float64) / 5
    position_decay = 1 - 10*t**3 + 15*t**4 - 6*t**5
    slope_decay = 5 * (t - 6*t**3 + 8*t**4 - 3*t**5)
    for start in range(0, len(xyz), 60):
        stop = min(start + 60, len(xyz))
        width = min(stop - start, 6)
        if start:
            velocity = (result[start - 1] - result[start - 2]).astype(np.float64)
            offset = result[start - 1].astype(np.float64) + velocity - xyz[start]
            slope = velocity - (xyz[min(start + 1, len(xyz) - 1)].astype(np.float64) - xyz[start])
            xyz[start:start+width] += (position_decay[:width, None, None] * offset +
                                       slope_decay[:width, None, None] * slope).astype(np.float32)
            previous = rotations[start - 1].astype(np.float64)
            wanted = previous @ rotations[start - 2].astype(np.float64).swapaxes(-1, -2) @ previous
            delta = wanted @ rotations[start].astype(np.float64).swapaxes(-1, -2)
            angle = Rotation.from_matrix(delta).as_rotvec()
            warp = Rotation.from_rotvec((position_decay[:width, None, None] * angle).reshape(-1, 3))
            rotations[start:start+width] = warp.as_matrix().reshape(width, 22, 3, 3) @ rotations[start:start+width]
        result[start:stop] = fixed_body(xyz[start:stop], rotations[start:stop], offsets)
    return result


def save_xyz(output, name, positions):
    if positions.shape[1:] != (22, 3) or not np.isfinite(positions).all():
        raise ValueError(f"Invalid joint tracks for {name}")
    relative = Path("positions") / (name + ".npy")
    np.save(output / relative, positions, allow_pickle=False)
    return relative.as_posix()


def prepare_humanml(args, offsets):
    ev_path = args.hml_metadata / "evaluator_intervals.jsonl"
    if ev_path.is_file():
        intervals = read_jsonl(ev_path)
    else:
        import json
        manifest = json.loads((args.hml_prepared / "manifest.json").read_text(encoding="utf-8"))
        intervals = [
            {"id": row["id"], "start": int(row.get("start", 0)), "end": int(row["end"])}
            for row in manifest["records"] if row["split"] == "train" and int(row["end"]) - int(row.get("start", 0)) >= 57
        ]
    files = {}
    rows = []
    for interval in intervals:
        name = interval["id"]
        motion = args.hml_prepared / "motions" / f"{name}.npy"
        if name not in files:
            raw = load_array(motion)
            source = native_humanml(args.humanml, name, len(raw))
            alternate = fitted_humanml(raw, offsets)
            files[name] = (save_xyz(args.output, f"hml_native_{name}", source),
                           save_xyz(args.output, f"hml_fixed_{name}", alternate), len(source))
        reference, alternate, length = files[name]
        start, end = interval["start"], min(interval["end"], length)
        if end - start < 57:
            raise ValueError(f"Insufficient common HumanML3D frames for {name}")
        rows.append(dict(dataset="hml", split="train", id=name, start=start, end=end,
                         motion=os.path.relpath(motion.resolve(), args.output.resolve()),
                         reference_motion=reference, alternate_motion=alternate))
    return rows


def prepare_babel(args, offsets):
    rec_path = args.babel_metadata / "evaluator_recordings.jsonl"
    if rec_path.is_file():
        records = read_jsonl(rec_path)
    else:
        import json
        manifest = json.loads((args.babel_prepared / "manifest.json").read_text(encoding="utf-8"))
        seen = set()
        records = []
        for row in manifest["records"]:
            if row["split"] != "train" or row.get("dataset", "babel") != "babel" or row["id"] in seen:
                continue
            seen.add(row["id"])
            records.append({"id": row["id"], "source": row.get("source"), "frames": None})
    selected = {row["id"] for row in records}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"The memmapped array .*", module=r"joblib[.]numpy_pickle")
        native = {str(row["babel_id"]): row for row in joblib.load(args.train_archive, mmap_mode="r")
                  if str(row["babel_id"]) in selected}
    template = load_array(args.humanml / "new_joints" / "000021.npy")[0]
    lengths = np.linalg.norm(template - template[np.asarray(PARENTS)], axis=-1)
    source_lengths = np.linalg.norm(offsets, axis=-1)
    rows = []
    for row in records:
        name = row["id"]
        sample = native[name]
        if sample["fps"] != 30 or (row.get("source") and source_key(sample["fname"]) != row["source"]):
            raise ValueError(f"BABEL recording {name} does not match the annotation")
        raw = load_array(args.babel_prepared / "motions" / f"{name}.npy")
        positions = sample["joint_positions"][:, :22].astype(np.float32) @ Z_UP_TO_Y_UP.astype(np.float32).T
        if len(raw) != len(positions) or (row.get("frames") is not None and len(raw) != row["frames"]):
            raise ValueError(f"BABEL recording {name} has a different frame count")
        standard = retarget(positions, lengths)
        rotations = rotation_6d_rows_to_matrix(raw[:, 132:264].reshape(-1, 22, 6)).astype(np.float32)
        body = fixed_body(raw[:, :66].reshape(-1, 22, 3), rotations, offsets).astype(np.float64)
        fitted = np.zeros_like(body)
        fitted[:, 0] = body[:, 0] * (lengths[5] + lengths[8]) / (source_lengths[5] + source_lengths[8])
        for joint, parent in enumerate(PARENTS[1:], 1):
            fitted[:, joint] = fitted[:, parent] + (body[:, joint] - body[:, parent]) * (
                float(lengths[joint]) / source_lengths[joint])
        rows.append(dict(dataset="babel", split="train", id=name, start=0, end=len(raw),
                         motion=save_xyz(args.output, f"babel_fixed_{name}", fitted.astype(np.float32)),
                         reference_motion=save_xyz(args.output, f"babel_standard_{name}", standard)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--humanml", type=Path, required=True, help="Original 20 Hz HumanML3D files")
    parser.add_argument("--hml-prepared", type=Path, required=True, help="Output directory of prepare_hml.py")
    parser.add_argument("--babel-prepared", type=Path, required=True, help="Training output directory of prepare_babel.py")
    parser.add_argument("--train-archive", type=Path, required=True, help="Official TEACH BABEL train.pth.tar")
    parser.add_argument("--hml-metadata", type=Path, default=RELEASE / "hml")
    parser.add_argument("--babel-metadata", type=Path, default=RELEASE / "babel")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (args.output / "positions").mkdir(parents=True)
    offsets = load_array(args.hml_prepared / "train_bone_offsets.npy")
    rows = prepare_humanml(args, offsets) + prepare_babel(args, offsets)
    write_manifest(args.output, "babel", rows)


if __name__ == "__main__":
    main()
