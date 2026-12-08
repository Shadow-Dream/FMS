"""Rebuild BABEL training clips, held-out reference motions and control targets."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import warnings

import numpy as np

from common import RELEASE, humanml_replay, load_array, read_jsonl, save_motion, write_manifest
from motion import PARENTS, rotations_from_angles
from prepare_hml import deterministic_heading_directions, encode_global268
from prepare_pairs import Z_UP_TO_Y_UP

CONTROL_JOINTS = [0, 10, 11, 15, 20, 21]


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
    annotations = json.loads(args.train_annotations.read_text(encoding="utf-8"))
    descriptions = {row["id"]: row["caption"] for row in actions}
    source_paths = {row["babel_id"]: row["source"] for row in actions + bridges}
    # Copy arrays from the archive before linear algebra.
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
    records = []
    for row in actions:
        start, end = row["action_start30"], row["action_stop30"]
        motion = motions[row["babel_id"]]
        if not 0 <= start < end <= len(samples[row["babel_id"]]["joint_positions"]):
            raise ValueError(f"BABEL action {row['id']} is outside its source")
        records.append({**row, "dataset": "babel", "split": "train", "motion": motion, "kind": "action",
                        "start": start, "end": end, "captions": [row["caption"]],
                        "instructions": [{"start": start, "end": end, "text": row["caption"],
                                          "duration_frames": round(30 * row["prompt_duration_native_seconds"])}]})
    for row in bridges:
        source = row["babel_id"]
        preceding, transition, following = row["native_segment_ids"]
        labels = {label["seg_id"]: label for label in annotations[source]["frame_ann"]["labels"]}
        if source_key(annotations[source]["feat_p"]) != row["source"] or not all(
                identifier in labels for identifier in (preceding, transition, following)):
            raise ValueError(f"BABEL transition {row['id']} does not match the source annotations")
        boundary = row["native_boundary30"]
        start, end = boundary - row["available_prefix30"], boundary + row["future_frames30"]
        if not 0 <= start < boundary < end <= len(samples[source]["joint_positions"]):
            raise ValueError(f"BABEL transition {row['id']} is outside its source")
        previous = labels[preceding]
        previous_text = descriptions.get(f"{source}:{preceding}", previous["raw_label"])
        records.append({**row, "dataset": "babel", "split": "train", "motion": motions[source], "kind": "transition",
                        "start": start, "end": end, "captions": [row["caption"]],
                        "instructions": [
                            {"start": start, "end": boundary, "text": previous_text,
                             "clock_start": min(start, int(30 * previous["start_t"]))},
                            {"start": boundary, "end": end, "text": row["caption"],
                             "duration_frames": round(30 * row["prompt_duration_native_seconds"])},
                        ]})
    return records + humanml_replay(args.humanml_manifest, args.output)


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


def sample_native(positions, frame20, frames30):
    time = frame20 + np.arange(frames30, dtype=np.float64) * (2 / 3)
    lo = time.astype(np.int64)
    hi = np.minimum(lo + 1, len(positions) - 1)
    return (positions[lo] + (time - lo)[:, None, None] * (positions[hi] - positions[lo])).astype(np.float32)


def save_references(path, clips):
    lengths = np.asarray([len(clip) for clip in clips], dtype=np.int64)
    if not len(lengths) or not (lengths > 0).all():
        raise ValueError(f"Empty reference set for {path.name}")
    motion = np.zeros((len(clips), int(lengths.max()), 22, 3), dtype=np.float32)
    for destination, clip in zip(motion, clips, strict=True):
        destination[:len(clip)] = clip
    np.savez_compressed(path, motion=motion, lengths=lengths)


def prepare_reference(args):
    template = load_array(args.humanml_template)[0]
    lengths = np.linalg.norm(template - template[np.asarray(PARENTS)], axis=-1).astype(np.float32)
    offsets = load_array(args.humanml_manifest.parent / "train_bone_offsets.npy").copy()
    offsets[1:] *= (lengths[1:] / np.linalg.norm(offsets[1:], axis=-1))[:, None]
    np.save(args.output / "bone_offsets.npy", offsets.astype(np.float32), allow_pickle=False)

    @lru_cache(maxsize=64)
    def positions(key):
        path = args.source / f"{key}.npy"
        joints = load_array(path)[:, :22]
        return retarget(joints.astype(np.float32) @ Z_UP_TO_Y_UP.astype(np.float32).T, lengths)

    streams = read_jsonl(args.release / "test_streams.jsonl")
    transitions = read_jsonl(args.release / "test_transition_reference.jsonl")
    query_arrays, transition_arrays, targets = {}, {}, {}
    source_keys = {}
    records = []
    native_transitions = []
    for stream in streams:
        reference = place_stream(stream["segments"], positions)
        if len(reference) != stream["frames30"]:
            raise ValueError(f"BABEL stream {stream['index']} has an inconsistent length")
        targets[str(stream["index"])] = reference
        action_tracks = []
        for row in stream["segments"]:
            start, stop = row["source_start20"], row["source_stop20"]
            source = positions(row["source"])
            if not 0 <= start < stop <= len(source):
                raise ValueError(f"BABEL action {row['id']} is outside its reference source")
            source_keys[row["babel_source_id"]] = row["source"]
            action = source[start:stop:2]
            query_arrays[row["id"]] = action.reshape(-1, 66)
            action_tracks.append(action)
        name = f"stream_{stream['index']:02d}"
        positions_file = f"{name}_xyz.npy"
        np.save(args.output / positions_file, reference, allow_pickle=False)
        reference_file = f"{name}_actions.npz"
        save_references(args.output / reference_file, action_tracks)
        values = np.zeros((len(reference), 268), dtype=np.float32)
        mask = np.zeros_like(values, dtype=bool)
        columns = (3 * np.asarray(CONTROL_JOINTS)[:, None] + np.arange(3)).ravel()
        values[::3, columns] = reference[::3, CONTROL_JOINTS].reshape(-1, len(columns))
        mask[::3, columns] = True
        control_file = f"{name}_control.npz"
        np.savez_compressed(args.output / control_file, values=values, mask=mask)
        instructions = [
            {"start": row["start30"], "end": row["stop30"], "start60": row["start60"],
             "end60": row["stop60"], "text": row["text"],
             "retrieval_caption": row.get("retrieval_caption", row["text"])}
            for row in stream["segments"]
        ]
        records.append({"id": name, "dataset": "babel", "split": "test", "motion": positions_file,
                        "reference_xyz": True, "control": control_file, "action_reference": reference_file,
                        "captions": [instructions[0]["text"]], "instructions": instructions})
    for row in transitions:
        start, end = row["start20"], row["start20"] + row["frames20"]
        source = positions(row["source"])
        if not 0 <= start < end <= len(source):
            raise ValueError(f"BABEL transition {row['id']} is outside its reference source")
        transition_arrays[row["id"]] = source[start:end:2].reshape(-1, 66)
        native_transitions.append(sample_native(source, start, row["frames20"] * 3 // 2))
    np.savez(args.output / "action_reference10.npz", **query_arrays)
    np.savez(args.output / "transition_reference10.npz", **transition_arrays)
    np.savez(args.output / "control_reference30.npz", **targets)
    save_references(args.output / "transition_references.npz", native_transitions)
    save_references(args.output / "motion_references.npz", [
        sample_native(poses, 0, (len(poses) * 3 + 1) // 2)
        for key in source_keys.values() for poses in [positions(key)]
    ])
    print(f"Prepared {len(query_arrays):,} action windows, {len(transitions):,} transition windows and {len(streams)} control streams")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--release", type=Path, default=RELEASE / "babel", help="FMS metadata directory")
    parser.add_argument("--train-archive", type=Path, help="TEACH 30 Hz BABEL train.pth.tar")
    parser.add_argument("--train-annotations", type=Path, help="Official BABEL train.json")
    parser.add_argument("--humanml-manifest", type=Path, required=True, help="Prepared HumanML3D training manifest")
    parser.add_argument("--source", type=Path, help="AMASS 20 Hz neutral joint directory for the test reference")
    parser.add_argument("--humanml-template", type=Path, help="HumanML3D new_joints/000021.npy")
    args = parser.parse_args()
    if not (args.train_archive or args.source):
        parser.error("provide --train-archive, --source, or both")
    if args.source and not args.humanml_template:
        parser.error("--source requires --humanml-template")
    if args.train_archive and not args.train_annotations:
        parser.error("--train-archive requires --train-annotations")
    args.output.mkdir(parents=True)
    training = prepare_training(args) if args.train_archive else []
    testing = prepare_reference(args) if args.source else []
    geometry = {"bone_offsets": "bone_offsets.npy"} if args.source else {}
    write_manifest(args.output, "babel", training + testing, **geometry)


if __name__ == "__main__":
    main()
