"""Reconstruct cleaned LINGO actions and TRUMANS parts from the native releases."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial.transform import Rotation

from common import RELEASE, load_array, read_jsonl, save_motion, write_manifest
from motion import fill_motion_features, forward_kinematics, load_rest, pose_features, pose_headings, rotations_from_angles


ROOM_BOUNDS = np.array([[-3., 0., -4.], [3., 2., 4.]])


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


def save_room(args, identifier):
    source = load_array(args.source / "Scene" / f"{identifier}.npy")
    if source.shape != (300, 100, 400) or source.dtype != np.bool_:
        raise ValueError(f"Unexpected 2 cm XYZ occupancy for room {identifier}")
    relative = Path("scenes") / f"{identifier}.npz"
    (args.output / relative.parent).mkdir(exist_ok=True)
    np.savez_compressed(args.output / relative, occupancy=source, bounds=ROOM_BOUNDS)
    return relative.as_posix()


def control_targets(instructions, motion, offset, first, last):
    targets = []
    goal = None
    for instruction in instructions:
        frame = instruction["native_frame"] - offset
        if not first <= frame < last:
            raise ValueError(f"Control frame {frame} is outside the generated portion {first}:{last}")
        joints = instruction["joint_ids"]
        axes = instruction["axes"]
        for joint in joints:
            position = motion[frame, 3 * joint:3 * joint + 3].tolist()
            targets.append(dict(frame=frame, joint=joint, position=position, axes=axes))
            if joint == 0:
                goal = [value if axis in axes else 0. for axis, value in enumerate(position)]
        if instruction.get("heading"):
            heading = pose_headings(motion[frame:frame + 1, 132:138])[0]
            targets.append(dict(frame=frame, heading=heading.tolist()))
    return targets, goal


def prepare_lingo(args, records, patches, generation, controls):
    rest, parents = load_rest(args.smplx, 22)
    names = ["human_orient", "human_pose", "transl_aligned", "start_idx", "end_idx"]
    orient, body, translation, starts, ends = [load_array(args.source / f"{name}.npy") for name in names]
    with (args.source / "text_aug.pkl").open("rb") as source:
        texts = pickle.load(source)
    with (args.source / "scene_name.pkl").open("rb") as source:
        scenes = pickle.load(source)
    output_rows, evaluator_rows = [], []
    rooms = {}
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
        action = patches.apply(encoded[boundary:], row["motion_patch"])
        history_motion = patches.apply(encoded[:boundary], row["history_patch"])
        motion = fill_motion_features(np.concatenate((history_motion, action)))
        output = save_motion(args.output, "motions", identifier, motion)
        entry = dict(id=identifier, split=row["split"], motion=output, captions=texts[index],
                     start=boundary, end=len(motion), history_start=0, clock_start=boundary)
        evaluator_rows.append(entry)
        if row["split"] == "train" or identifier in generation:
            scene = row["scene"]
            if scene not in rooms:
                rooms[scene] = save_room(args, scene)
            runtime = {**entry, "scene": rooms[scene]}
            if identifier in generation:
                sequence = generation[identifier]
                first = boundary + sequence["start_frame"]
                last = boundary + sequence["end_frame"]
                if not boundary <= first < last <= len(motion):
                    raise ValueError(f"Invalid generation interval for {identifier}")
                targets, goal = control_targets(controls[identifier], motion, history, first + 30, min(last, first + 300))
                runtime.update(start=first, end=last, targets=targets, goal=goal,
                               clock_start=sequence["instruction_start_native"] - history)
            output_rows.append(runtime)
    return output_rows, evaluator_rows


def trumans_arrays(source):
    names = ("seg_name", "frame_id", "human_joints", "human_orient", "human_pose", "scene_list", "scene_flag")
    arrays = {name: load_array(source / f"{name}.npy") for name in names}
    sequence = arrays["seg_name"]
    boundaries = np.r_[0, np.flatnonzero(sequence[1:] != sequence[:-1]) + 1, len(sequence)]
    ranges = {str(sequence[begin]): (int(begin), int(end)) for begin, end in zip(boundaries, boundaries[1:])}
    if len(ranges) != len(boundaries) - 1:
        raise ValueError("TRUMANS recording names must uniquely identify contiguous source ranges")
    return arrays, ranges


@lru_cache(maxsize=8)
def recorded_object_poses(path, length):
    objects = np.load(path, allow_pickle=True).item()
    matrices = {}
    for name, packet in objects.items():
        angle = np.asarray(packet["rotation"], dtype=np.float64)
        keys = [key for key in ("location", "translation", "position") if key in packet]
        if angle.shape != (length, 3) or len(keys) != 1:
            raise ValueError(f"Incorrect recorded rotation clock or translation field for {path}/{name}")
        position = np.asarray(packet[keys[0]], dtype=np.float64)
        if position.shape != angle.shape:
            raise ValueError(f"Incorrect recorded translation clock for {path}/{name}")
        valid = np.isfinite(angle).all(-1) & np.isfinite(position).all(-1)
        matrix = np.full((length, 4, 4), np.nan, dtype=np.float64)
        matrix[valid] = np.eye(4)
        matrix[valid, :3, :3] = Rotation.from_euler("xyz", angle[valid]).as_matrix()
        matrix[valid, :3, 3] = position[valid]
        matrices[name] = matrix
    return matrices


@lru_cache(maxsize=256)
def registered_object_points(path):
    import trimesh

    with np.load(path, allow_pickle=False) as data:
        mesh = trimesh.Trimesh(vertices=data["vertices"], faces=data["faces"], process=False)
    return mesh.voxelized(0.02).fill().points


def prepare_object_tracks(args, native, registration, row, begin, finish):
    names, flags, matrix_store = native
    slots = flags[begin:finish]
    joint_objects = np.flatnonzero((slots >= 0).any(axis=0))
    length = finish - begin
    by_name, points = {}, []
    missing = np.zeros(length, dtype=bool)
    for index in joint_objects:
        name = str(names[index])
        slot = slots[:, index]
        active = slot >= 0
        if np.any(slot[active] >= matrix_store.shape[1]):
            raise ValueError(f"Invalid native pose slot for {name}")
        matrices = np.full((length, 4, 4), np.nan, dtype=np.float64)
        matrices[active] = matrix_store[np.arange(begin, finish)[active], slot[active]]
        missing |= active & (~np.isfinite(matrices).all(axis=(1, 2)) |
                             (np.abs(matrices[:, :3, 3]).max(axis=1) > 1e6))
        identifier = f"chair:{name}"
        by_name[identifier] = matrices
        points.append(load_array(args.source / "Object_chairs" / "Object" / f"{name}.npy"))
    chair_by_base = defaultdict(list)
    for name, matrices in by_name.items():
        chair_by_base[name.removeprefix("chair:").split("(", 1)[0]].append(np.isfinite(matrices[:, 3, 3]))
    if registration["pose_source"]:
        pose = args.source / "Object_all" / "Object_pose" / f'{registration["pose_source"]}.npy'
        tracks = recorded_object_poses(pose, row["source_frames"])
        for name, matrices in tracks.items():
            matrices = matrices[row["start"]:row["end"]].copy()
            excluded = np.logical_or.reduce(chair_by_base[name]) if name in chair_by_base else np.zeros(length, bool)
            missing |= ~excluded & ~np.isfinite(matrices).all(axis=(1, 2))
            matrices[excluded] = np.nan
            by_name[f"track:{name}"] = matrices
            points.append(registered_object_points(args.scenes / row["scene"] / f"{name}.npz"))
    missing[row["invalid_object_frames"]] = True
    if not by_name:
        return None
    frames = np.flatnonzero(~missing)
    if not len(frames) or any(points_i.ndim != 2 or points_i.shape[1] != 3 or
                              not np.isfinite(points_i).all() for points_i in points):
        raise ValueError(f'Invalid observations for {row["id"]}')
    relative = Path("scene_tracks") / f'{row["id"]}.npz'
    (args.output / relative.parent).mkdir(exist_ok=True)
    np.savez_compressed(args.output / relative, frames=frames,
                        matrices=np.stack(list(by_name.values()), axis=1)[frames],
                        names=np.array(list(by_name)), points=np.concatenate(points),
                        offsets=np.r_[0, np.cumsum([len(value) for value in points])])
    return relative.as_posix()


def default_scene_controls(generation, dataset, records_by_id=None):
    """Build deterministic evaluation controls for LINGO and TRUMANS cohorts."""
    spine_head = (3, 6, 9, 12, 15, 18, 21)
    result = {}
    for index, row in enumerate(generation):
        first = int(row["start_frame"])
        last = min(int(row["end_frame"]), first + 300)
        if dataset == "trumans" and records_by_id is not None:
            base = int(records_by_id[row["episode_id"]]["start"]) + first
        else:
            base = int(row["instruction_start_native"])
        span_end = base + (last - first) - 1
        mid = base + 30 + (last - first - 30) // 2
        mode, cycle = index % 3, index // 3
        if mode == 0:
            spec = [{"native_frame": span_end, "joint_ids": [0], "axes": [0, 2], "heading": True}]
        elif mode == 1:
            spec = [{"native_frame": mid, "joint_ids": [21 if cycle % 2 == 0 else 20], "axes": [0, 1, 2]}]
        else:
            spec = [
                {"native_frame": mid, "joint_ids": [spine_head[cycle % 7]], "axes": [0, 1, 2]},
                {"native_frame": span_end, "joint_ids": [0], "axes": [0, 2]},
            ]
        result[row["id"]] = spec
    return result


def trumans_evaluator(args, arrays, ranges, records, annotations_by_part, descriptions):
    ev_path = args.metadata / "evaluator_intervals.jsonl"
    if ev_path.is_file():
        annotations = read_jsonl(ev_path)
    else:
        # Derive evaluator intervals from the TRUMANS records, annotations, and captions.
        annotations = []
        seen = set()
        for row in records:
            part = row["id"]
            for task in annotations_by_part.get(part, {}).values():
                seg_id = task["source_segment_id"]
                if seg_id in seen or seg_id not in descriptions:
                    continue
                seen.add(seg_id)
                caps = [descriptions[seg_id][idx] for idx in task.get("full_caption_indices", range(6))][:6]
                if len(caps) != 6:
                    continue
                annotations.append({
                    "id": seg_id,
                    "recording": row["recording"],
                    "split": row["split"],
                    "start": int(row["start"] + task["start_frame"]),
                    "end": int(row["start"] + task["end_frame"]),
                    "captions": caps,
                })
    folder = args.output / "tmr_positions"
    folder.mkdir(exist_ok=True)
    positions = {}
    rows = []
    for row in annotations:
        if args.split and row["split"] != args.split:
            continue
        name = row["recording"]
        if name not in positions:
            lo, hi = ranges[name]
            relative = Path("tmr_positions") / f"{name}.npy"
            np.save(args.output / relative, arrays["human_joints"][lo:hi, :22], allow_pickle=False)
            positions[name] = relative.as_posix(), hi - lo
        relative, length = positions[name]
        if not 0 <= row["start"] < row["end"] <= length or len(row["captions"]) != 6:
            raise ValueError(f'Invalid evaluator annotation for {row["id"]}')
        rows.append({**row, "motion": relative})
    return rows


def prepare_trumans(args, records, patches, generation, controls):
    if args.scenes is None:
        raise ValueError("TRUMANS requires --scenes from export_trumans_scenes.py")
    arrays, ranges = trumans_arrays(args.source)
    native = tuple(load_array(args.source / f"{name}.npy") for name in ("object_list", "object_flag", "object_mat"))
    descriptions = {row["id"]: row["captions"] for row in read_jsonl(args.release / "captions.jsonl")}
    obj_src_path = args.metadata / "object_sources.jsonl"
    object_sources = ({row["id"]: row for row in read_jsonl(obj_src_path)} if obj_src_path.is_file() else {})
    tb_path = args.metadata / "target_bindings.jsonl"
    bindings = ({(row["part"], row["segment_id"]): row["target"] for row in read_jsonl(tb_path)}
                if tb_path.is_file() else {})
    peak_path = args.metadata / "peak_frames.jsonl"
    peaks = ({row["id"]: row["frames"] for row in read_jsonl(peak_path)} if peak_path.is_file() else {})
    annotations = defaultdict(dict)
    for annotation in read_jsonl(args.release / "annotations.jsonl"):
        annotations[annotation["part"]][annotation["segment_id"]] = annotation
        tgt = annotation.get("target")
        if tgt is not None and "binding" in tgt:
            bindings.setdefault((annotation["part"], annotation["segment_id"]), tgt["binding"])
    queries = defaultdict(list)
    for query in generation:
        queries[query["episode_id"]].append(query)
    output_rows = []
    rooms = {}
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
        entry = dict(id=identifier, split=row["split"], motion=save_motion(args.output, "motions", identifier, motion))
        if row["split"] == "train":
            output_rows.append({**entry, "training_stages": ["decoder", "encoder"],
                                "peak_frames": peaks.get(identifier, [])})
        tasks = annotations[identifier]
        for task in tasks.values():
            if not 0 <= task["start_frame"] < task["end_frame"] <= len(motion):
                raise ValueError(f'Task {task["segment_id"]} is outside {identifier}')
        if not queries[identifier] and not (
                row["split"] == "train" and any(task["training_eligible"] for task in tasks.values())):
            continue
        scene_id = row["scene"]
        if scene_id not in rooms:
            rooms[scene_id] = save_room(args, scene_id)
        registration = object_sources.get(row["recording"])
        if registration is None:
            import re
            pose_name = re.sub(r"_augment\d+$", "", row["recording"])
            pose_file = args.source / "Object_all" / "Object_pose" / f"{pose_name}.npy"
            registration = {"id": row["recording"], "pose_source": pose_name if pose_file.is_file() else None,
                            "scene": scene_id}
        if registration["scene"] != scene_id:
            raise ValueError(f"TRUMANS scene registration differs for {identifier}")
        track_file = prepare_object_tracks(args, native, registration, row, begin, finish)
        scene = {**entry, "scene": rooms[scene_id]}
        if track_file is not None:
            scene["scene_tracks"] = track_file

        def scene_goal(task):
            binding = bindings.get((identifier, task["segment_id"]))
            if task["target"]["mode"] == "fixed_world":
                binding = {"world": task["target"]["world"]}
            if binding is None:
                raise ValueError(f'Missing goal binding for {identifier}/{task["segment_id"]}')
            if track_file is not None:
                return {"goal_binding": binding}
            if "world" in binding:
                return {"goal": binding["world"]}
            raise ValueError(f"Object goal without registered observations for {identifier}")

        if row["split"] == "train":
            for task in tasks.values():
                if not task["training_eligible"]:
                    continue
                caption_ranges = defaultdict(list)
                captions = descriptions[task["source_segment_id"]]
                for caption, spans in zip(captions, task["caption_ranges"], strict=True):
                    for first, last in spans:
                        if not 0 <= first < last <= len(motion):
                            raise ValueError(f'Invalid caption interval for {task["segment_id"]}')
                        caption_ranges[first, last].append(caption)
                for (first, last), words in caption_ranges.items():
                    output_rows.append({**scene, **scene_goal(task),
                                        "id": f'{identifier}:{task["segment_id"]}:{first}-{last}',
                                        "training_stages": ["generator"], "start": first, "end": last,
                                        "clock_start": task["start_frame"], "captions": words})
        for query in queries[identifier]:
            task = tasks[query["segment_id"]]
            first, last = query["start_frame"], query["end_frame"]
            if not 0 <= first < last <= len(motion):
                raise ValueError(f'Invalid generation interval for {query["id"]}')
            targets, _ = control_targets(controls[query["id"]], motion, start, first + 30, min(last, first + 300))
            descriptions_for_task = descriptions[task["source_segment_id"]]
            captions = [descriptions_for_task[index] for index in task["full_caption_indices"]]
            if len(captions) != 6:
                raise ValueError(f'Expected six generation descriptions for {query["id"]}')
            output_rows.append({**scene, **scene_goal(task), "id": query["id"], "start": first, "end": last,
                                "clock_start": query["instruction_start_native"] - start,
                                "captions": captions, "targets": targets})
    return output_rows, trumans_evaluator(args, arrays, ranges, records, annotations, descriptions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("lingo", "trumans"))
    parser.add_argument("--source", type=Path, required=True, help="Official extracted dataset directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--release", type=Path, help="FMS metadata directory")
    parser.add_argument("--metadata", type=Path, help="Additional FMS annotation directory")
    parser.add_argument("--smplx", type=Path, required=True, help="Official neutral (LINGO) or male (TRUMANS) SMPL-X model")
    parser.add_argument("--scenes", type=Path, help="Locally exported TRUMANS object meshes")
    parser.add_argument("--split", choices=("train", "val", "test"), help="Prepare only the selected split")
    args = parser.parse_args()
    args.release = args.release or RELEASE / args.dataset
    args.metadata = args.metadata or args.release
    all_records = read_jsonl(args.release / "records.jsonl")
    records_by_id = {record["id"]: record for record in all_records}
    if args.split:
        records = [record for record in all_records if record["split"] == args.split]
    else:
        records = [record for record in all_records if record["split"] in ("train", "val", "test")]
    if not records:
        raise ValueError("No retained records for the requested split")
    patches = MotionPatches(args.release / "repairs.npz")
    args.output.mkdir(parents=True)
    rest, parents = load_rest(args.smplx, 22)
    geometry = "rest_geometry.npz"
    np.savez(args.output / geometry, rest=rest.astype(np.float32), parents=parents)
    all_generation = read_jsonl(args.release / "generation_cohort.jsonl")
    generation = [row for row in all_generation if row["split"] == args.split] if args.split else all_generation
    ctrl_path = args.metadata / "task_controls.jsonl"
    if not generation:
        controls = {}
    elif ctrl_path.is_file():
        controls = {row["id"]: row["controls"] for row in read_jsonl(ctrl_path)}
    else:
        controls = default_scene_controls(all_generation, args.dataset, records_by_id)
    if args.dataset == "lingo":
        prepared, evaluator = prepare_lingo(args, records, patches, {row["id"]: row for row in generation}, controls)
    else:
        prepared, evaluator = prepare_trumans(args, records, patches, generation, controls)
    write_manifest(args.output, args.dataset, evaluator, name="tmr_manifest.json", rest_geometry=geometry)
    write_manifest(args.output, args.dataset, prepared, rest_geometry=geometry,
                   generation=generation, excluded=read_jsonl(args.release / "excluded.jsonl"))


if __name__ == "__main__":
    main()
