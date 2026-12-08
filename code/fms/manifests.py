"""A shared manifest for source motion, timed language, and task observations."""
import json
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from fms.config import FPS, FRAME_DIM
from fms.motion.global268 import encode_global268


def instruction_duration(instruction):
    frames = instruction.get("duration_frames", instruction["end"] - instruction["start"])
    if not isinstance(frames, (int, np.integer)) or frames <= 0:
        raise ValueError("The duration of an instruction must be a positive number of frames.")
    return frames / FPS


def _resample_pose(positions, rotations, fps):
    if fps == FPS:
        return positions, rotations
    from scipy.spatial.transform import Rotation, Slerp
    time = np.arange(len(positions)) / fps
    target = np.arange(int(np.floor(time[-1] * FPS + 1e-8)) + 1) / FPS
    if len(time) == 1:
        return positions, rotations
    flat = positions.reshape(len(time), -1)
    xyz = np.stack([np.interp(target, time, channel) for channel in flat.T], axis=-1)
    rotation = rotations.reshape(len(time), -1, 3, 3)
    sampled = np.stack([Slerp(time, Rotation.from_matrix(joint))(target).as_matrix()
                        for joint in rotation.swapaxes(0, 1)], axis=1)
    return xyz.reshape(-1, *positions.shape[1:]), sampled.reshape(-1, *rotations.shape[1:])


@lru_cache(maxsize=24)
def read_motion(path, fps=FPS):
    path = Path(path)
    if path.suffix == ".npy":
        if fps != FPS:
            raise ValueError("Packed Global-268 motion uses native 30 Hz features")
        motion = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as data:
            rate = float(data.get("fps", fps))
            xyz, rotations = _resample_pose(data["positions"], data["rotations"], rate)
            motion = encode_global268(xyz, rotations, support_height_y=float(data.get("floor", 0.0)))
    if motion.ndim not in (2, 3) or motion.shape[-1] != FRAME_DIM or not len(motion):
        raise ValueError("Expected [T,268] or [T,2,268] metric motion")
    if motion.ndim == 3 and motion.shape[1] != 2:
        raise ValueError("A paired record has exactly two participants")
    return motion


@dataclass(frozen=True)
class MotionRecord:
    folder: Path
    data: dict

    @property
    def motion(self):
        path = self.folder / self.data["motion"]
        if self.data.get("reference_xyz"):
            xyz = np.load(path, mmap_mode="r", allow_pickle=False)
            if (self.data["dataset"] != "babel" or self.data["split"] == "train"
                    or xyz.shape[1:] != (22, 3) or not len(xyz) or not np.isfinite(xyz).all()):
                raise ValueError("A BABEL cold-start reference requires finite 30 Hz XYZ tracks")
            return xyz
        return read_motion(path, self.data.get("fps", FPS))

    @property
    def bounds(self):
        start = int(self.data.get("start", 0))
        end = int(self.data.get("end", len(self.motion)))
        if not 0 <= int(self.data.get("history_start", 0)) <= start < end <= len(self.motion):
            raise ValueError("Motion interval and its preceding context must belong to the source")
        return start, end

    @property
    def captions(self):
        return self.data.get("captions", [])

    def individual_caption(self, role):
        captions = self.data.get("role_captions") or self.data.get("participant_captions") or []
        caption = captions[role] if 0 <= role < len(captions) else None
        if isinstance(caption, list):
            caption = next((text for text in caption if isinstance(text, str) and text.strip()), None)
        return caption.strip() if isinstance(caption, str) and caption.strip() else None

    def conditioning_text(self, role=-1):
        caption = self.individual_caption(role)
        return caption if caption is not None else self.captions[0]

    @property
    def scene(self):
        if "scene" in self.data:
            from fms.adaptation.scene.observations import read_scene
            return read_scene(self.folder / self.data["scene"])
        return None

    def scene_at(self, frame):
        scene = self.scene
        if "scene_tracks" not in self.data:
            return scene, self.data.get("goal")
        from fms.adaptation.scene.observations import observed_scene, read_object_tracks

        tracks = read_object_tracks(self.folder / self.data["scene_tracks"])
        return observed_scene(scene, tracks, frame, self.data.get("goal_binding"))

    def geometry_path(self, field):
        if field not in self.data:
            raise ValueError(f"Run dataset preparation to provide {field} for {self.data['dataset']}")
        return self.folder / self.data[field]

    def instructions(self):
        start, end = self.bounds
        rows = self.data.get("instructions") or [
            dict(start=start, end=end, text=self.captions[0]),
        ]
        boundary = start
        for row in rows:
            if int(row["start"]) != boundary or int(row["end"]) <= boundary:
                raise ValueError("Instructions must cover the clip in consecutive, nonempty intervals")
            boundary = int(row["end"])
        if boundary != end:
            raise ValueError("Instructions must end at the clip endpoint")
        return rows

    def targets(self):
        start, end = self.bounds
        value = np.zeros((end - start, FRAME_DIM), dtype=np.float32)
        mask = np.zeros_like(value, dtype=bool)
        heading = np.zeros((end - start, 2), dtype=np.float32)
        heading_mask = np.zeros_like(heading, dtype=bool)
        if "control" in self.data:
            with np.load(self.folder / self.data["control"], allow_pickle=False) as controls:
                value[:] = controls["values"][start:end]
                mask[:] = controls["mask"][start:end]
                heading[:] = controls.get("heading", np.zeros((end, 2), dtype=np.float32))[start:end]
                heading_mask[:] = controls.get("heading_mask", np.zeros((end, 2), dtype=bool))[start:end]
        for target in self.data.get("targets", []):
            frame = int(target["frame"]) - start
            if not 0 <= frame < len(value):
                raise ValueError("Target time must lie inside the annotation")
            if "position" in target:
                axes = np.asarray(target.get("axes", [0, 1, 2]), dtype=int)
                columns = 3 * int(target.get("joint", 0)) + axes
                value[frame, columns] = np.asarray(target["position"])[axes]
                mask[frame, columns] = True
            if "heading" in target:
                heading[frame] = target["heading"]
                heading_mask[frame] = True
        trajectory = self.data.get("pelvis_trajectory")
        if trajectory:
            frame = np.asarray([point["frame"] - start for point in trajectory])
            position = np.asarray([point["position"] for point in trajectory])
            if np.any(np.diff(frame) <= 0) or not (0 <= frame[0] <= frame[-1] < len(value)):
                raise ValueError("Pelvis trajectory times must increase within the annotation")
            dense = np.arange(frame[0], frame[-1] + 1)
            xyz = np.stack([np.interp(dense, frame, axis) for axis in position.T], axis=-1)
            value[dense, :3] = xyz
            mask[dense, :3] = True
            value[dense[1:], 66:69] = np.diff(xyz, axis=0)
            mask[dense[1:], 66:69] = True
        return value, mask, heading, heading_mask


def read_manifest(path, *, split=None, default_dataset=None):
    path = Path(path)
    with path.open(encoding="utf-8") as source:
        document = json.load(source)
    dataset = document.get("dataset", default_dataset)
    geometry = {key: document[key] for key in ("rest_geometry", "bone_offsets") if key in document}
    records = []
    for row in document["records"]:
        if split is not None and row["split"] != split:
            continue
        data = {"dataset": dataset, **geometry, **row}
        if data["dataset"] == "inter-x":
            data["dataset"] = "interx"
        if data["dataset"] == "interhuman" and "effective_frames" in data:
            # The source array keeps its final state for TMR's parent-interval
            # floor fitting. Only transitions in the interval are scored.
            data.setdefault("end", data["effective_frames"])
        records.append(MotionRecord(path.parent, data))
    return records



def prepare(config, manifest, destination):
    """Convert source poses to Global-268 while preserving splits and annotation timing."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    records = read_manifest(manifest, default_dataset=config["dataset"])
    exported = []
    sources, attachments = {}, {}
    for record in records:
        metadata = dict(record.data)
        source = (record.folder / metadata["motion"]).resolve()
        if source not in sources:
            name = f"motion_{len(sources):04d}.npy"
            np.save(destination / name, np.asarray(record.motion, dtype=np.float32), allow_pickle=False)
            sources[source] = name
        # Annotation coordinates use the model timeline independently of source FPS.
        record.bounds
        metadata["motion"] = sources[source]
        metadata["fps"] = FPS
        for field in ("scene", "scene_tracks", "control", "action_reference", "rest_geometry", "bone_offsets"):
            if field in metadata:
                path = (record.folder / metadata[field]).resolve()
                if path not in attachments:
                    name = f"observation_{len(attachments):04d}{path.suffix}"
                    shutil.copyfile(path, destination / name)
                    attachments[path] = name
                metadata[field] = attachments[path]
        exported.append(metadata)
    with (destination / "manifest.json").open("w", encoding="utf-8") as target:
        json.dump({"records": exported}, target, indent=2)
        target.write("\n")
