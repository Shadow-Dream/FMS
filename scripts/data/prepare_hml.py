"""Rebuild the FMS HumanML3D subset using the Global-268 conversion in FMS."""

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from common import parser_for, read_jsonl, save_motion, write_manifest
from motion import PARENTS, global_rotations


FPS = 30
ROTATION_TOLERANCE = 2e-5
CONTACT_JOINTS = (7, 10, 8, 11)
CONTACT_HEIGHTS = np.array((0.12, 0.05, 0.12, 0.05))


def _rotation_matrices(value):
    rotations = np.asarray(value, dtype=np.float64)
    if rotations.shape[-2:] != (3, 3) or not np.isfinite(rotations).all():
        raise ValueError("Expected finite 3 × 3 rotation matrices")
    grams = rotations.swapaxes(-1, -2) @ rotations
    if not np.allclose(grams, np.eye(3), atol=ROTATION_TOLERANCE, rtol=ROTATION_TOLERANCE):
        raise ValueError("Rotation matrices must be orthonormal")
    if not np.allclose(np.linalg.det(rotations), 1, atol=ROTATION_TOLERANCE, rtol=ROTATION_TOLERANCE):
        raise ValueError("Rotation matrices must have determinant one")
    return rotations


def matrix_to_rotation_6d_rows(matrix):
    """Store the first two rows of each orientation matrix."""
    matrices = _rotation_matrices(matrix)
    return matrices[..., :2, :].reshape(*matrices.shape[:-2], 6)


def rotation_6d_rows_to_matrix(value):
    """Build the rotation rows [e1, e2, e1 × e2] by Gram–Schmidt."""
    encoded = np.asarray(value, dtype=np.float64)
    if encoded.shape[-1:] != (6,) or not np.isfinite(encoded).all():
        raise ValueError("Expected finite rotations with six row coordinates")
    first, second = np.split(encoded, 2, axis=-1)
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if (first_norm < 1e-10).any():
        raise ValueError("Rotation has a degenerate first row")
    first = first / first_norm
    second = second - (first * second).sum(-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if (second_norm < 1e-10).any():
        raise ValueError("Rotation rows are collinear")
    second = second / second_norm
    return np.stack((first, second, np.cross(first, second)), axis=-2)


def deterministic_heading_directions(root_rotations):
    """Return the normalized XZ projection of a root axis for each pose.

    Use the forward axis when its vertical component c satisfies |c| <= 0.5.
    For c > 0.5 use negated up, and for c < -0.5 use up.
    """
    roots = _rotation_matrices(root_rotations)
    if roots.ndim != 3:
        raise ValueError("Expected root rotations with shape [N, 3, 3]")
    forward, upward = roots[..., 2], roots[..., 1]
    vertical = forward[:, 1]
    direction = np.where((vertical > .5)[:, None], -upward,
                         np.where((vertical < -.5)[:, None], upward, forward))
    direction[:, 1] = 0
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    return direction, np.abs(vertical) > .5, vertical


@dataclass(frozen=True)
class WindowPlacement:
    rotation: np.ndarray
    origin: np.ndarray

    @classmethod
    def from_pose(cls, anchor=None, *, extrapolate=False):
        # Align by the inverse yaw. For streaming, the horizontal origin is
        # Pi_XZ(p_last + v_last) from the latest executed pelvis.
        if anchor is None:
            return cls(np.eye(3), np.zeros(3))
        root = rotation_6d_rows_to_matrix(np.asarray(anchor[132:138], dtype=np.float64)[None])
        heading, _, _ = deterministic_heading_directions(root)
        x, _, z = heading[0]
        rotation = np.array([[z, 0, -x], [0, 1, 0], [x, 0, z]])
        base = np.array(anchor[:3], dtype=np.float64)
        if extrapolate:
            base += anchor[66:69]
        base[1] = 0
        return cls(rotation, base)

    def local(self, motion):
        return transform_global268(motion, self.rotation, self.origin)

    def world(self, motion):
        return transform_global268(motion, self.rotation.T, -self.rotation @ self.origin)

    def points(self, position):
        return (position - self.origin) @ self.rotation.T


def transform_global268(motion, rotation, origin):
    """Apply p' = Q(p - b), v' = Qv, and R'_root = Q R_root to the full window."""
    result = np.array(motion, dtype=np.float64, copy=True)
    shape = result.shape[:-1]
    position = result[..., :66].reshape(*shape, 22, 3)
    velocity = result[..., 66:132].reshape(*shape, 22, 3)
    result[..., :66] = ((position - origin) @ rotation.T).reshape(*shape, 66)
    result[..., 66:132] = (velocity @ rotation.T).reshape(*shape, 66)
    root = rotation @ rotation_6d_rows_to_matrix(result[..., 132:138])
    result[..., 132:138] = root[..., :2, :].reshape(*shape, 6)
    return result.astype(np.float32)


def encode_global268(positions_yup, local_rotations, *, fps=FPS,
                     foot_contacts=None, support_height_y=0.):
    """Encode m_t = [p_t, v_t, r_t, theta_t, f_t] in 268 channels.

    Incoming displacement is v_t = p_t - p_(t-1) in meters per frame.
    Contact at t describes the incoming interval and uses height at t-1.

    Inputs may have one body or a shared participant axis. The root rotation
    is global and the remaining joints use parent-relative rotations.
    """
    if not np.isclose(float(fps), FPS, rtol=0, atol=1e-7):
        raise ValueError("Global-268 source poses must be sampled at 30 Hz")
    positions = np.asarray(positions_yup, dtype=np.float64)
    rotations = np.asarray(local_rotations)
    if (positions.ndim not in (3, 4) or positions.shape[-2:] != (22, 3) or
            0 in positions.shape or not np.isfinite(positions).all()):
        raise ValueError("Expected finite joint positions with shape [T, 22, 3] or [T, A, 22, 3]")
    if rotations.shape != (*positions.shape[:-1], 3, 3):
        raise ValueError("Each joint position must have one matching rotation")
    if not np.isfinite(support_height_y):
        raise ValueError("Support height must be finite")
    shape = positions.shape[:-2]
    displacement = np.zeros_like(positions)
    displacement[1:] = positions[1:] - positions[:-1]
    six_d = matrix_to_rotation_6d_rows(rotations)

    contact = np.zeros((*shape, 4))
    if foot_contacts is None:
        speed = np.square(displacement[1:, ..., CONTACT_JOINTS, :]).sum(-1)
        heights = positions[:-1, ..., CONTACT_JOINTS, 1] - support_height_y
        contact[1:] = (speed < .001) & (heights < CONTACT_HEIGHTS)
    else:
        intervals = np.asarray(foot_contacts)
        if (intervals.shape != contact[1:].shape or not np.isfinite(intervals).all() or
                ((intervals < 0) | (intervals > 1)).any()):
            raise ValueError("Contact labels must provide four values in [0, 1] per observed interval")
        contact[1:] = intervals

    return np.concatenate((positions.reshape(*shape, 66), displacement.reshape(*shape, 66),
                           six_d.reshape(*shape, 132), contact), axis=-1).astype(np.float32)


def convert_motionstreamer(features):
    """Integrate the full 272-D source and encode a single Global-268 timeline."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != 272 or not len(features) or not np.isfinite(features).all():
        raise ValueError("Expected a finite, nonempty 30 Hz MotionStreamer array of shape [T, 272]")
    relative = rotation_6d_rows_to_matrix(features[:, 2:8])
    heading = relative.copy()
    for frame in range(1, len(heading)):
        heading[frame] = relative[frame] @ heading[frame - 1]
    world = heading.transpose(0, 2, 1)
    delta = np.zeros((len(features), 3), dtype=np.float64)
    delta[:, (0, 2)] = features[:, :2]
    delta[1:] = np.einsum("tij,tj->ti", world[:-1], delta[1:])
    joints = features[:, 8:74].reshape(-1, 22, 3) @ heading
    joints += np.cumsum(delta, axis=0)[:, None]
    rotations = rotation_6d_rows_to_matrix(features[:, 140:272].reshape(-1, 22, 6))
    rotations[:, 0] = world @ rotations[:, 0]
    motion = encode_global268(joints.astype(np.float32), rotations.astype(np.float32))
    return WindowPlacement.from_pose(motion[0]).local(motion)


def read_annotations(path, frames):
    by_interval = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        caption, _, start, end = line.rsplit("#", 3)
        start, end = float(start), float(end)
        start = 0.0 if math.isnan(start) else start
        end = 0.0 if math.isnan(end) else end
        if start == end == 0:
            interval = (0, None)
        elif 0 <= start < end:
            # Include native frames whose timestamps lie in [start, end).
            interval = (math.ceil(start * FPS - 1e-7), min(frames, math.ceil(end * FPS - 1e-7)))
        else:
            continue
        if caption.strip() and (interval[1] is None or interval[0] < interval[1]):
            by_interval[interval].add(caption.strip())
    return {
        interval: sorted(by_interval[interval])
        for interval in sorted(by_interval, key=lambda bounds: (bounds[0], bounds[1] or 0))
    }


def train_body_offsets(poses):
    rotations = rotation_6d_rows_to_matrix(poses[:, 132:264].reshape(-1, 22, 6)).astype(np.float32)
    parent_rotations = global_rotations(rotations)[:, PARENTS]
    joints = poses[:, :66].reshape(-1, 22, 3)
    bones = joints - joints[:, PARENTS]
    local = np.einsum("...ji,...j->...i", parent_rotations, bones)
    return local.mean(axis=0)


def sample_default_controls(cohort, seed=1234):
    """Deterministically sample spatial control schedules for the HumanML3D test cohort."""
    rng = np.random.default_rng(seed)
    prefix = int(cohort["prefix_frames"])
    control_pool = np.array([0, 10, 11, 15, 20, 21], dtype=int)
    specs = {}
    for reference in cohort["records"]:
        end = int(reference["evaluated_frames"])
        k = int(rng.integers(1, 5))
        dense_joints = sorted(rng.choice(control_pool, size=k, replace=False).tolist())
        # Keyframes spaced every 60 frames (2 s) after the prefix, matching the evaluation horizon.
        frames = list(range(prefix + 57, end, 60))
        if not frames:
            frames = [end - 1]
        sparse_targets = [[f, j] for f in frames for j in dense_joints]
        specs[reference["id"]] = {
            "id": reference["id"],
            "dense_joints": dense_joints,
            "sparse_targets": sparse_targets,
            "full_body_frames": frames,
        }
    return specs


def prepare_controls(output, cohort, records, metadata=None, *, seed=1234):
    specifications = ({row["id"]: row for row in read_jsonl(metadata)}
                      if metadata is not None else sample_default_controls(cohort, seed=seed))
    if specifications.keys() != {row["id"] for row in cohort["records"]}:
        raise ValueError("The spatial task index must cover the HumanML3D test cohort")
    by_id = {row["id"]: row for row in records if row["split"] == "test"}
    variants = {name: [] for name in ("root_xyz", "root_xz", "dense", "sparse", "full_body")}
    prefix = int(cohort["prefix_frames"])
    for reference in cohort["records"]:
        identifier = reference["id"]
        row = by_id[identifier]
        specification = specifications[identifier]
        motion = np.load(output / row["motion"], mmap_mode="r", allow_pickle=False)
        end = reference["evaluated_frames"]
        for name, rows in variants.items():
            if name.startswith("root_"):
                frames, joints = np.arange(prefix, end, 3), np.array([0])
            elif name == "dense":
                frames, joints = np.arange(prefix, end), np.asarray(specification["dense_joints"], dtype=int)
            elif name == "full_body":
                frames, joints = np.asarray(specification["full_body_frames"], dtype=int), np.arange(22)
            else:
                frames, joints = np.asarray(specification["sparse_targets"], dtype=int).reshape(-1, 2).T
            if name != "sparse":
                frames, joints = np.repeat(frames, len(joints)), np.tile(joints, len(frames))
            if not len(frames) or np.any((frames < prefix) | (frames >= end) | (joints < 0) | (joints >= 22)):
                raise ValueError(f"Invalid HumanML3D control schedule for {identifier}/{name}")
            axes = np.array([0, 2] if name == "root_xz" else [0, 1, 2])
            columns = 3 * joints[:, None] + axes
            values = np.zeros((end, 268), dtype=np.float32)
            mask = np.zeros_like(values, dtype=bool)
            values[frames[:, None], columns] = motion[frames[:, None], columns]
            mask[frames[:, None], columns] = True
            relative = Path("controls") / name / f"{identifier}.npz"
            (output / relative.parent).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output / relative, values=values, mask=mask)
            rows.append({**row, "end": end, "control": relative.as_posix()})
    for name, rows in variants.items():
        write_manifest(output, "hml", rows, name=f"control_{name}.json")


def main():
    parser = parser_for("hml", "MotionStreamer's local 30 Hz HumanML3D directory")
    parser.add_argument("--split", choices=("train", "val", "test"), help="Prepare only the selected split")
    parser.add_argument("--controls", type=Path, help="Optional custom task_controls.jsonl (otherwise sampled deterministically)")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for deterministic control sampling")
    args = parser.parse_args()
    splits = (args.split,) if args.split else ("train", "val", "test")
    sources = {
        split: (args.release / "split" / f"{split}.txt").read_text(encoding="utf-8").split()
        for split in splits
    }
    args.output.mkdir(parents=True)
    records = []
    lengths = {}
    training_poses = []
    for split, ids in sources.items():
        for identifier in ids:
            if not identifier.removeprefix("M").isdecimal():
                raise ValueError(f"Invalid HumanML3D ID {identifier!r}")
            source = np.load(args.source / "motion_data" / f"{identifier}.npy", allow_pickle=False)
            motion = convert_motionstreamer(source)
            if split == "train":
                training_poses.append(motion[0].copy())
            lengths[identifier] = len(motion)
            captions = read_annotations(args.source / "texts" / f"{identifier}.txt", len(motion))
            if not captions:
                raise ValueError(f"Missing valid captions for {identifier}")
            if split != "train":
                full = (0, None)
                selected = captions.get(full)
                if selected is None:
                    selected = sorted({text for group in captions.values() for text in group})
                captions = {full: selected}
            path = save_motion(args.output, "motions", identifier, motion)
            records.extend(
                {"id": identifier, "split": split, "start": start, "end": len(motion) if end is None else end,
                 "motion": path, "captions": text}
                for (start, end), text in captions.items()
            )
    if "test" in sources:
        test = json.loads((args.release / "test_cohort.json").read_text(encoding="utf-8"))
        expected = {row["id"]: row["source_frames"] for row in test["records"]}
        actual = {identifier: lengths[identifier] for identifier in sources["test"] if lengths[identifier] >= 60}
        if expected != actual:
            raise ValueError("The local MotionStreamer files do not match the released HumanML3D test cohort")
        prepare_controls(args.output, test, records, args.controls, seed=args.seed)
    elif args.controls:
        parser.error("--controls requires the test split")
    if training_poses:
        np.save(args.output / "train_bone_offsets.npy", train_body_offsets(np.stack(training_poses)), allow_pickle=False)
    write_manifest(args.output, "hml", records)


if __name__ == "__main__":
    main()
