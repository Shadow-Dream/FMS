"""Rebuild BABEL training clips, held-out reference motions and control targets."""

import argparse
from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np

from common import RELEASE, load_array, read_jsonl, save_motion, write_manifest
from motion import rotations_from_angles
from prepare_hml import deterministic_heading_directions, encode_global268
from prepare_pairs import PARENTS, Z_UP_TO_Y_UP


def source_key(path):
    parts = Path(str(path).replace("\\", "/")).with_suffix("").parts
    # The TEACH release prefixes some paths with an AMASS archive name.
    if parts[0] == "pose_data":
        parts = parts[1:]
    if len(parts) > 3:
        parts = parts[-3:]
    return "/".join(parts)


def convert_training_sequence(source):
    positions = np.array(source["joint_positions"][:, :22], dtype=np.float32) @ Z_UP_TO_Y_UP.astype(np.float32).T
    rotations = rotations_from_angles(np.array(source["poses"][:, :66]).reshape(-1, 22, 3)).astype(np.float32)
    rotations[:, 0] = Z_UP_TO_Y_UP.astype(np.float32) @ rotations[:, 0]
    directions, _, _ = deterministic_heading_directions(rotations[:1, 0])
    x, _, z = directions[0]
    yaw = np.array([[z, 0, -x], [0, 1, 0], [x, 0, z]])
    origin = positions[0, 0].astype(np.float64)
    origin[1] = positions[..., 1].min()
    aligned = np.einsum("ij,...j->...i", yaw, positions.astype(np.float64) - origin)
    rotations = rotations.astype(np.float64)
    rotations[:, 0] = np.einsum("ij,tjk->tik", yaw, rotations[:, 0])
    return encode_global268(aligned, rotations)


def prepare_training(args):
    import joblib

    actions = read_jsonl(args.release / "train_annotations.jsonl")
    bridges = read_jsonl(args.release / "train_transitions.jsonl")
    source_paths = {row["babel_id"]: row["source"] for row in actions + bridges}
    # Arrays from the legacy archive are copied before linear algebra.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"The memmapped array .*", module=r"joblib[.]numpy_pickle")
        samples = {str(row["babel_id"]): row for row in joblib.load(args.train_archive, mmap_mode="r")
                   if str(row["babel_id"]) in source_paths}
    motions = {}
    for identifier, source in source_paths.items():
        sample = samples[identifier]
        key = source_key(sample["fname"])
        if sample["fps"] != 30 or key != source:
            raise ValueError(f"BABEL training source {identifier} differs from the release")
        motions[identifier] = save_motion(args.output, "motions", identifier, convert_training_sequence(sample))
    return [{**row, "motion": motions[row["babel_id"]], "kind": "action"} for row in actions] + [
        {**row, "motion": motions[row["babel_id"]], "kind": "transition"} for row in bridges
    ]


def retarget(positions, lengths):
    # HumanML3D uniform-skeleton evaluation, before cropping or downsampling.
    xyz = np.asarray(positions, dtype=np.float64)
    parents = np.asarray(PARENTS)
    source_lengths = np.linalg.norm(xyz[0, 1:] - xyz[0, parents[1:]], axis=-1).astype(np.float32)
    scale = np.float32((lengths[5] + lengths[8]) / (source_lengths[4] + source_lengths[7]))
    result = np.empty_like(xyz)
    result[:, 0] = xyz[:, 0] * scale
    for joint, parent in enumerate(PARENTS[1:], 1):
        delta = xyz[:, joint] - xyz[:, parent]
        norms = np.linalg.norm(delta, axis=-1, keepdims=True)
        unit = np.divide(delta, norms, out=np.zeros_like(delta), where=norms > 0)
        result[:, joint] = result[:, parent] + unit * lengths[joint]
    result = result.astype(np.float32)
    result[..., 1] -= result[..., 1].min()
    return result


def facing(points):
    side = points[1] - points[2] + points[16] - points[17]
    angle = np.arctan2(side[2], side[0])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def place_stream(segments, get_positions):
    placed = []
    previous = None
    for row in segments:
        positions = get_positions(row["source"])
        physical = (2 * np.arange(row["start30"], row["stop30"]) - row["start60"]) / 3 + row["source_start20"]
        lo = np.floor(physical).astype(int)
        hi = np.minimum(np.ceil(physical).astype(int), len(positions) - 1)
        xyz = positions[lo] + (physical - lo)[:, None, None] * (positions[hi] - positions[lo])
        origin = xyz[0, 0].copy()
        origin[1] = 0
        xyz = (xyz - origin) @ facing(xyz[0]).T
        if previous is not None:
            xyz = xyz @ facing(previous[-1])
            xyz += previous[-1, 0] * [1, 0, 1]
        placed.append(xyz)
        previous = xyz
    return np.concatenate(placed).astype(np.float32)


def prepare_reference(args):
    template = load_array(args.humanml_template)[0]
    lengths = np.linalg.norm(template - template[np.asarray(PARENTS)], axis=-1).astype(np.float32)

    @lru_cache(maxsize=64)
    def positions(key):
        path = args.source / f"{key}.npy"
        joints = load_array(path)[:, :22]
        return retarget(joints.astype(np.float32) @ Z_UP_TO_Y_UP.astype(np.float32).T, lengths)

    streams = read_jsonl(args.release / "test_streams.jsonl")
    transitions = read_jsonl(args.release / "test_transition_reference.jsonl")
    query_arrays, transition_arrays, targets = {}, {}, {}
    for stream in streams:
        reference = place_stream(stream["segments"], positions)
        if len(reference) != stream["frames30"]:
            raise ValueError(f"BABEL stream {stream['index']} has an inconsistent length")
        targets[str(stream["index"])] = reference
        for row in stream["segments"]:
            start, stop = row["source_start20"], row["source_stop20"]
            source = positions(row["source"])
            if not 0 <= start < stop <= len(source):
                raise ValueError(f"BABEL action {row['id']} is outside its reference source")
            query_arrays[row["id"]] = source[start:stop:2].reshape(-1, 66)
    for row in transitions:
        start, end = row["start20"], row["start20"] + row["frames20"]
        source = positions(row["source"])
        if not 0 <= start < end <= len(source):
            raise ValueError(f"BABEL transition {row['id']} is outside its reference source")
        transition_arrays[row["id"]] = source[start:end:2].reshape(-1, 66)
    np.savez(args.output / "action_reference10.npz", **query_arrays)
    np.savez(args.output / "transition_reference10.npz", **transition_arrays)
    np.savez(args.output / "control_reference30.npz", **targets)
    print(f"Prepared {len(query_arrays):,} action windows, {len(transitions):,} transition windows and {len(streams)} control streams")
    return streams, transitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--release", type=Path, default=RELEASE / "babel", help="FMS metadata directory")
    parser.add_argument("--train-archive", type=Path, help="TEACH 30 Hz BABEL train.pth.tar")
    parser.add_argument("--source", type=Path, help="AMASS 20 Hz neutral joint directory for the test reference")
    parser.add_argument("--humanml-template", type=Path, help="HumanML3D new_joints/000021.npy")
    args = parser.parse_args()
    if not (args.train_archive or args.source):
        parser.error("provide --train-archive, --source, or both")
    if args.source and not args.humanml_template:
        parser.error("--source requires --humanml-template")
    args.output.mkdir(parents=True)
    training = prepare_training(args) if args.train_archive else []
    streams, transitions = prepare_reference(args) if args.source else ([], [])
    write_manifest(args.output, "babel", training, test_streams=streams, test_transition_reference=transitions,
                   control_joints=[0, 10, 11, 15, 20, 21], control_fps=10)


if __name__ == "__main__":
    main()
