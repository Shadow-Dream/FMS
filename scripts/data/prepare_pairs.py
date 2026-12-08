"""Prepare InterHuman or Inter-X motion pairs in participant order."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import pickle
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from common import RELEASE, load_array, read_jsonl, save_motion, write_manifest
from motion import PARENTS, fill_motion_features, forward_kinematics, load_rest, pose_features, rotations_from_angles


Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def interhuman_body(source, initial_root, identifier):
    xyz = source[:, :66].reshape(-1, 22, 3).astype(np.float64)
    columns = source[:, 186:312].reshape(-1, 21, 3, 2).astype(np.float64)
    first = columns[..., 0]
    first /= np.linalg.norm(first, axis=-1, keepdims=True)
    second = columns[..., 1] - (first * columns[..., 1]).sum(-1, keepdims=True) * first
    second /= np.linalg.norm(second, axis=-1, keepdims=True)
    local = np.stack((first, second, np.cross(first, second)), axis=-1)

    # Recover the omitted root rotations using the pelvis and its rigid children.
    world_at_start = np.empty((22, 3, 3))
    world_at_start[0] = Rotation.from_rotvec(initial_root).as_matrix()
    offsets = np.zeros((22, 3))
    for joint, parent in enumerate(PARENTS[1:], 1):
        offsets[joint] = world_at_start[parent].T @ (xyz[0, joint] - xyz[0, parent])
        world_at_start[joint] = world_at_start[parent] @ local[0, joint - 1]
    fixed = offsets[[1, 2, 3]]
    moving = xyz[:, [1, 2, 3]] - xyz[:, :1]
    left, _, right = np.linalg.svd(np.einsum("tji,jk->tik", moving, fixed))
    signs = np.ones((len(xyz), 3))
    signs[:, -1] = np.linalg.det(left @ right)
    root = (left * signs[:, None, :]) @ right
    rotations = np.concatenate((root[:, None], local), axis=1)
    rebuilt = forward_kinematics(rotations, xyz[:, 0], offsets_to_rest(offsets), PARENTS)
    error = np.abs(rebuilt - xyz).max()
    if not np.isfinite(error) or error > 1e-4:
        raise ValueError(f"{identifier} is inconsistent with the original InterHuman skeleton")
    rotations[:, 0] = Z_UP_TO_Y_UP @ root
    motion = pose_features(xyz @ Z_UP_TO_Y_UP.T, rotations)
    motion[1:, 66:132] = np.diff(motion[:, :66], axis=0)
    return motion


def offsets_to_rest(offsets):
    rest = np.zeros_like(offsets)
    for joint, parent in enumerate(PARENTS[1:], 1):
        rest[joint] = rest[parent] + offsets[joint]
    return rest


def read_lines(path):
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def load_interhuman_roles(path, identifier, roles, archive):
    captions = []
    for role in roles:
        if "text" in role:
            captions.append(role["text"])
        else:
            person = role["source_person"]
            member = f"data/annots_individual/person{person}/{identifier}.txt"
            text = archive.read(member).decode("utf-8") if archive else (path / member).read_text(encoding="utf-8")
            captions.append(text.strip())
    return captions


def prepare_interhuman(args, rows):
    if args.in2in is None:
        raise ValueError("InterHuman requires --in2in with the in2IN data archive or extraction directory")
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(args.in2in)) if args.in2in.is_file() else None
        records = []
        for row in rows:
            identifier = row["id"]
            with (args.source / "motions" / f"{identifier}.pkl").open("rb") as source:
                native = pickle.load(source)
            pair = []
            for person in ("person1", "person2"):
                processed = load_array(args.source / "motions_processed" / person / f"{identifier}.npy")
                if len(processed) != row["frames"]:
                    raise ValueError(f"{identifier} has a different length in the official release")
                pair.append(interhuman_body(processed, native[person]["root_orient"][0], f"{identifier}/{person}"))
            record = {**row, "motion": save_motion(args.output, "motions", identifier, np.stack(pair, 1)),
                      "captions": read_lines(args.source / "annots" / f"{identifier}.txt")}
            if "roles" in row:
                record["participant_captions"] = load_interhuman_roles(args.in2in, identifier, row["roles"], archive)
            records.append(record)
    return records


def interx_motion(source, rest, parents, identifier):
    if source.ndim != 3 or source.shape[1:] != (56, 6):
        raise ValueError(f"Invalid Inter-X body parameter shape for {identifier}")
    joints, local = [], []
    for person in (slice(0, 3), slice(3, 6)):
        rotations = rotations_from_angles(source[:, :55, person])
        positions = forward_kinematics(rotations, np.zeros((len(source), 3)), rest, parents)
        positions += source[:, 55, person][:, None]
        joints.append(positions)
        local.append(rotations[:, :22])
    floor = [float(positions[..., 1].min()) for positions in joints]
    if abs(floor[0] - floor[1]) >= 1e-4:
        raise ValueError(f"{identifier} has inconsistent source floor heights")
    xyz = np.stack([positions[:, :22] for positions in joints], axis=1)
    xyz[..., 1] -= floor[0]
    return fill_motion_features(pose_features(xyz, np.stack(local, axis=1)))


def prepare_interx(args, rows):
    import h5py

    if args.smplx is None or args.interx_texts is None or args.remogen is None:
        raise ValueError("Inter-X requires --smplx, --interx-texts and --remogen")
    rest, parents = load_rest(args.smplx, 55)
    with (args.source / "annots" / "interaction_order.pkl").open("rb") as source:
        role_order = pickle.load(source)
    with ExitStack() as stack:
        captions_zip = stack.enter_context(ZipFile(args.interx_texts)) if args.interx_texts.is_file() else None
        caption_members = ({Path(name).stem: name for name in captions_zip.namelist()
                            if name.endswith(".txt") and "__MACOSX" not in name} if captions_zip else {})
        files = {
            split: stack.enter_context(h5py.File(args.source / "processed" / "motions" / f"{split}.h5", "r"))
            for split in sorted({row["split"] for row in rows})
        }
        records = []
        for row in rows:
            identifier = row["id"]
            data = files[row["split"]][identifier][:]
            if len(data) != row["frames"]:
                raise ValueError(f"{identifier} has a different length in the official release")
            motion = interx_motion(data, rest, parents, identifier)
            actor = 1 - int(role_order[identifier])
            if actor not in (0, 1):
                raise ValueError(f"Invalid actor index for {identifier}")
            path = args.interx_texts / f"{identifier}.txt"
            if captions_zip and identifier in caption_members:
                text = captions_zip.read(caption_members[identifier]).decode("utf-8-sig")
                captions = [line.strip() for line in text.splitlines() if line.strip()]
            else:
                captions = [line.split("#", 1)[0] for line in read_lines(path)] if path.is_file() else []
            roles = args.remogen / f"{identifier}.json"
            role_texts = [[], []]
            if roles.is_file():
                for pair in json.loads(roles.read_text(encoding="utf-8-sig")):
                    role_texts[actor].append("".join(pair["actor_sentences"]).strip())
                    role_texts[1 - actor].append("".join(pair["reactor_sentences"]).strip())
            if not captions and row["split"] == "train" and all(role_texts):
                captions = [f"Person 1: {first} Person 2: {second}"
                            for first, second in zip(*role_texts, strict=True)]
            if (row["split"] == "train" or len(motion) >= 60) and (not captions or not all(role_texts)):
                raise ValueError(f"Missing official interaction or participant captions for {identifier}")
            records.append({
                **row,
                "motion": save_motion(args.output, "motions", identifier, motion),
                "captions": captions,
                "original_actor": actor,
                "participant_captions": role_texts,
            })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("interhuman", "inter-x"))
    parser.add_argument("--source", type=Path, required=True, help="Official extracted dataset directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--release", type=Path, help="FMS metadata directory")
    parser.add_argument("--split", choices=("train", "val", "test"), help="Prepare only the selected split")
    parser.add_argument("--in2in", type=Path, help="Official in2IN data archive or its extraction root")
    parser.add_argument("--smplx", type=Path, help="Neutral SMPL-X model for Inter-X")
    parser.add_argument("--interx-texts", type=Path, help="Official Inter-X texts.zip or extracted text directory")
    parser.add_argument("--remogen", type=Path, help="ReMoGen extracted Inter-X single_person_texts directory")
    args = parser.parse_args()
    release = args.release or RELEASE / args.dataset
    rows = read_jsonl(release / "pairs.jsonl")
    if args.split:
        rows = [row for row in rows if row["split"] == args.split]
    if not rows:
        raise ValueError("No pairs for the requested split")
    args.output.mkdir(parents=True)
    prepare = {"interhuman": prepare_interhuman, "inter-x": prepare_interx}[args.dataset]
    records = prepare(args, rows)
    write_manifest(args.output, args.dataset, records)
    if any(not row["captions"] for row in records):
        write_manifest(args.output, args.dataset, [row for row in records if row["captions"]],
                       name="tmr_manifest.json")


if __name__ == "__main__":
    main()
