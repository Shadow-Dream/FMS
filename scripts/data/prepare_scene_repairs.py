"""Reconstruct cleaned LINGO actions and TRUMANS parts from the native releases."""

import argparse
from collections import defaultdict
from pathlib import Path
import pickle

import numpy as np

from common import RELEASE, load_array, read_jsonl, save_motion, write_manifest
from motion import fill_motion_features, forward_kinematics, load_rest, pose_features, rotations_from_angles


class MotionPatches:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as payload:
            self.index = payload["index"]
            self.value = payload["value"]
        if self.index.ndim != 1 or self.index.shape != self.value.shape:
            raise ValueError(f"Invalid patch archive {path}")

    def apply(self, base, patch):
        offset, length = patch
        if not 0 <= offset <= offset + length <= len(self.index):
            raise ValueError(f"Invalid archive range {patch}")
        indices = self.index[offset:offset + length]
        if length and int(indices[-1]) >= base.size:
            raise ValueError("Patch index outside of the source interval")
        result = base.copy(order="C")
        result.reshape(-1)[indices] = self.value[offset:offset + length]
        return fill_motion_features(result)


def prepare_lingo(args, records, patches):
    if args.smplx is None:
        raise ValueError("LINGO requires --smplx with the neutral SMPL-X model")
    rest, parents = load_rest(args.smplx, 22)
    names = ["human_orient", "human_pose", "transl_aligned", "start_idx", "end_idx"]
    orient, body, translation, starts, ends = [load_array(args.source / f"{name}.npy") for name in names]
    with (args.source / "text_aug.pkl").open("rb") as source:
        texts = pickle.load(source)
    with (args.source / "scene_name.pkl").open("rb") as source:
        scenes = pickle.load(source)
    output_rows = []
    for row in records:
        identifier = row["id"]
        index = row["annotation_index"]
        history, start, end = (row[field] for field in ("history_start", "start", "end"))
        if (int(starts[index]), int(ends[index])) != (start, end) or scenes[start] != row["scene"]:
            raise ValueError(f"{identifier} does not match the official LINGO bounds and scene")
        if not 0 <= history <= start < end <= len(orient):
            raise ValueError(f"Invalid LINGO interval for {identifier}")
        frames = end - history
        angles = np.concatenate((orient[history:end].reshape(frames, 1, 3),
                                 body[history:end].reshape(frames, 21, 3)), axis=1)
        rotations = rotations_from_angles(angles)
        joints = forward_kinematics(rotations, translation[history:end], rest, parents)
        encoded = pose_features(joints, rotations)
        boundary = start - history
        motion = patches.apply(encoded[boundary:], row["motion_patch"])
        history_motion = patches.apply(encoded[:boundary], row["history_patch"])
        output_rows.append({
            **row,
            "motion": save_motion(args.output, "motions", identifier, motion),
            "history": save_motion(args.output, "history", identifier, history_motion),
            "captions": texts[index],
            "scene_occupancy": f"Scene/{row['scene']}.npy",
        })
    return output_rows


def trumans_arrays(source):
    names = ("seg_name", "frame_id", "human_joints", "human_orient", "human_pose", "scene_list", "scene_flag")
    arrays = {name: load_array(source / f"{name}.npy") for name in names}
    sequence = arrays["seg_name"]
    boundaries = np.r_[0, np.flatnonzero(sequence[1:] != sequence[:-1]) + 1, len(sequence)]
    ranges = {str(sequence[begin]): (int(begin), int(end)) for begin, end in zip(boundaries, boundaries[1:])}
    if len(ranges) != len(boundaries) - 1:
        raise ValueError("TRUMANS recording names must uniquely identify contiguous source ranges")
    return arrays, ranges


def prepare_trumans(args, records, patches):
    arrays, ranges = trumans_arrays(args.source)
    descriptions = {row["id"]: row["captions"] for row in read_jsonl(args.release / "captions.jsonl")}
    captions = defaultdict(list)
    for annotation in read_jsonl(args.release / "annotations.jsonl"):
        captions[annotation["part"]].append({
            **annotation, "captions": descriptions[annotation["source_segment_id"]],
        })
    output_rows = []
    for row in records:
        identifier = row["id"]
        lo, hi = ranges[row["recording"]]
        start, end = row["start"], row["end"]
        begin, finish = lo + start, lo + end
        source_frames = row["source_frames"]
        scene_indices = arrays["scene_flag"][begin:finish]
        if (hi - lo != source_frames or not 0 <= start < end <= source_frames or
                not np.array_equal(arrays["frame_id"][begin:finish], np.arange(start, end)) or
                not np.all(scene_indices == scene_indices[0]) or
                str(arrays["scene_list"][scene_indices[0]]) != row["scene"]):
            raise ValueError(f"{identifier} does not match the official TRUMANS time and scene")
        frames = end - start
        angles = np.concatenate((arrays["human_orient"][begin:finish].reshape(frames, 1, 3),
                                 arrays["human_pose"][begin:finish].reshape(frames, 21, 3)), axis=1)
        base = pose_features(arrays["human_joints"][begin:finish, :22], rotations_from_angles(angles))
        motion = patches.apply(base, row["motion_patch"])
        output_rows.append({
            **row,
            "motion": save_motion(args.output, "motions", identifier, motion),
            "source_array_start": begin,
            "source_array_end": finish,
            "scene_occupancy": f"Scene/{row['scene']}.npy",
            "scene_mesh": f"Scene_mesh/{row['scene']}.obj",
            "tasks": captions[identifier],
        })
    return output_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("lingo", "trumans"))
    parser.add_argument("--source", type=Path, required=True, help="Official extracted dataset directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--release", type=Path, help="FMS metadata directory")
    parser.add_argument("--smplx", type=Path, help="Neutral SMPL-X model for LINGO")
    parser.add_argument("--split", choices=("train", "val", "test"), help="Prepare only the selected split")
    args = parser.parse_args()
    args.release = args.release or RELEASE / args.dataset
    records = read_jsonl(args.release / "records.jsonl")
    if args.split:
        records = [record for record in records if record["split"] == args.split]
    if not records:
        raise ValueError("No retained records for the requested split")
    patches = MotionPatches(args.release / "repairs.npz")
    args.output.mkdir(parents=True)
    prepare = {"lingo": prepare_lingo, "trumans": prepare_trumans}[args.dataset]
    prepared = prepare(args, records, patches)
    generation = read_jsonl(args.release / "generation_cohort.jsonl")
    if args.split:
        generation = [row for row in generation if row["split"] == args.split]
    write_manifest(args.output, args.dataset, prepared, source_root=str(args.source.resolve()),
                   generation=generation, excluded=read_jsonl(args.release / "excluded.jsonl"))


if __name__ == "__main__":
    main()
