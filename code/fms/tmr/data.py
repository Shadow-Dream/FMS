"""Valid motion intervals and paired representation views for TMR training."""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

from fms.config import FPS, FRAME_DIM
from fms.manifests import MotionRecord
from .features import articulated_xyz, pair_features, xyz, xyz_features

TMR_FPS = 10
STRIDE = FPS // TMR_FPS
LEFT_JOINTS = (1, 4, 7, 10, 13, 16, 18, 20)
RIGHT_JOINTS = (2, 5, 8, 11, 14, 17, 19, 21)
MIRRORED_JOINTS = np.arange(22)
MIRRORED_JOINTS[list(LEFT_JOINTS + RIGHT_JOINTS)] = RIGHT_JOINTS + LEFT_JOINTS


@lru_cache(maxsize=24)
def mapped_array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True)
class MotionInterval:
    record: MotionRecord
    start: int
    end: int

    @property
    def length(self):
        return self.end - self.start

    def positions(self, field="motion", *, frames=slice(None), geometry=None):
        path = self.record.folder / self.record.data[field]
        values = self.record.motion if field == "motion" and path.suffix == ".npz" else mapped_array(path)
        sample = values[frames]
        if geometry is not None and sample.shape[-1] == FRAME_DIM:
            return articulated_xyz(sample, *geometry)
        return xyz(sample)


def motion_intervals(records, datasets, split, minimum, *, paired=False):
    for record in records:
        if record.data["split"] != split or record.data["dataset"] not in datasets:
            continue
        if record.data.get("fps", FPS) != FPS:
            raise ValueError("TMR manifest intervals use a prepared 30 Hz timeline.")
        interval = MotionInterval(record, int(record.data.get("start", 0)), 0)
        positions = interval.positions()
        end = int(record.data.get("end", len(positions)))
        if not 0 <= interval.start < end <= len(positions):
            raise ValueError(f"Invalid TMR interval in {record.data['motion']}.")
        expected = (2, 22, 3) if paired else (22, 3)
        if positions.shape[1:] != expected:
            raise ValueError(f"Expected position frames shaped {expected} in {record.data['motion']}.")
        if end - interval.start >= minimum:
            yield MotionInterval(record, interval.start, end)


def rounded_window(length, limit, minimum, rng):
    # Round in native frames before taking every third frame.
    count = min(length, limit) // 4 * 4 - 4 * (rng.integers(3) == 2)
    return max(min(length, minimum), count)


def mirrored_caption(caption, *, turns):
    words = {"left": "right", "right": "left"}
    pattern = r"left|right"
    if turns:
        words["clockwise"] = "counterclockwise"
        pattern += r"|clockwise|(?:counter|anti)[- ]?clockwise"

    def replace(match):
        word = match.group()
        mirrored = words.get(word.lower(), "clockwise")
        if word.isupper():
            return mirrored.upper()
        return mirrored.capitalize() if word[0].isupper() else mirrored

    return re.sub(rf"\b(?:{pattern})\b", replace, caption, flags=re.IGNORECASE)


def floor_relative(positions):
    values = positions.copy()
    values[..., 1] -= values[..., 1].min(axis=(0, 2), keepdims=True)
    return values


class RetrievalDataset(Dataset):
    """Sample one caption per training interval and retain all validation folds."""

    def __init__(self, records, config, *, training):
        self.config, self.training = config, training
        self.paired = config["objective"] in ("paired_posterior", "paired_contrastive")
        self.geometry = None
        self.epoch = 0
        self.intervals = list(motion_intervals(
            records, {config["dataset"]}, "train" if training else "val",
            config["window"]["minimum_train_frames"] if training else config["validation"]["minimum_frames"],
            paired=self.paired,
        ))
        if not self.intervals:
            raise ValueError(f"No eligible {config['dataset']} {'training' if training else 'validation'} intervals.")
        if "geometry" in config["window"]:
            from fms.adaptation.scene.observations import rest_geometry

            self.geometry = rest_geometry(self.intervals[0].record.geometry_path("rest_geometry"), "cpu")
        count = config["validation"]["captions"]
        for interval in self.intervals:
            captions = interval.record.captions
            if not captions or not all(isinstance(text, str) and text.strip() for text in captions):
                raise ValueError("Every TMR interval needs nonempty text captions.")
            if count > 1 and len(captions) != count:
                raise ValueError(f"{config['dataset']} TMR expects {count} captions per interval.")

    def __len__(self):
        return len(self.intervals)

    def __getitem__(self, index):
        interval = self.intervals[index]
        rng = np.random.default_rng(np.random.SeedSequence([self.config["seed"], self.epoch, index]))
        captions = interval.record.captions
        window = self.config["window"]
        match window["crop"]:
            case "strided":
                available = (interval.length + STRIDE - 1) // STRIDE
                count = min(available, window["max_frames"] // STRIDE)
                offset = int(rng.integers(available - count + 1)) if self.training else 0
                start = interval.start + STRIDE * offset
                frames = slice(start, min(interval.end, start + STRIDE * count), STRIDE)
                clip = interval.positions(frames=frames, geometry=self.geometry)
                if self.training and not self.paired:
                    captions = [captions[int(rng.integers(len(captions)))]]
            case "native_parent":
                count = min(interval.length, window["max_frames"])
                start = interval.start + (int(rng.integers(interval.length - count + 1)) if self.training else 0)
                # Floor the native parent, including its endpoint when available,
                # before sampling at 10 Hz and taking displacement differences.
                clip = floor_relative(interval.positions()[start:start + count + 1])[:count:STRIDE]
            case _:
                start = interval.start
                count = interval.length if window["crop"] == "full" else min(interval.length, window["max_frames"])
                if self.training:
                    captions = [captions[int(rng.integers(len(captions)))]]
                    if window["crop"] == "rounded":
                        count = rounded_window(interval.length, count, window["minimum_crop_frames"], rng)
                        start += int(rng.integers(interval.length - count + 1))
                clip = interval.positions()[start:start + count:STRIDE]
        if self.training and self.paired:
            captions = [captions[int(rng.integers(len(captions)))]]
            if rng.random() < 0.5:
                clip = clip[:, ::-1]
            if rng.random() < 0.5:
                clip = clip[:, :, MIRRORED_JOINTS].copy()
                clip[..., 0] *= -1
                captions = [mirrored_caption(captions[0], turns=window["crop"] == "native_parent")]
        if not np.isfinite(clip).all():
            raise ValueError(f"Nonfinite joint positions in {interval.record.data['motion']}.")
        features = pair_features(clip, clip[0]) if self.paired else xyz_features(clip)
        return torch.from_numpy(features), captions[:self.config["validation"]["captions"]]

    def normalization_sequences(self):
        if self.config["window"]["crop"] == "native_parent":
            for interval in self.intervals:
                clip = floor_relative(interval.positions()[interval.start:interval.end + 1])[:interval.length:STRIDE]
                # The two participant orders contribute equally to the fitted statistics.
                yield torch.from_numpy(pair_features(clip, clip[0]))
                clip = clip[:, ::-1]
                yield torch.from_numpy(pair_features(clip, clip[0]))
        else:
            for row in self:
                yield row[0]


class AlignmentDataset(Dataset):
    """Synchronized native-rate views of the same ground-truth action."""

    def __init__(self, records, config):
        self.config = config
        self.epoch = 0
        settings = config["alignment"]
        self.hml = list(motion_intervals(records, {"hml"}, "train", settings["minimum_hml_frames"]))
        self.babel = []
        if settings["babel_probability"]:
            self.babel = list(motion_intervals(records, {"babel"}, "train", settings["minimum_babel_frames"]))
        if not self.hml or (settings["babel_probability"] and not self.babel):
            raise ValueError("BABEL alignment requires HML training views and BABEL views for mixed training.")
        for interval in self.hml + self.babel:
            fields = ["motion", "reference_motion"]
            if settings["babel_probability"] and interval.record.data["dataset"] == "hml":
                fields.append("alternate_motion")
            for field in fields[1:]:
                view = interval.positions(field)
                if view.shape[1:] != (22, 3) or len(view) < interval.end:
                    raise ValueError("Each aligned view must cover the same 30 Hz interval.")

    def __len__(self):
        return len(self.hml)

    def __getitem__(self, index):
        settings = self.config["alignment"]
        sequence = [self.config["seed"], self.epoch, index]
        if settings["babel_probability"]:
            sequence.append(settings["sampling_seed_offset"])
        rng = np.random.default_rng(np.random.SeedSequence(sequence))
        interval, field = self.hml[index], "motion"
        if settings["babel_probability"]:
            if rng.random() < settings["babel_probability"]:
                interval = self.babel[int(rng.integers(len(self.babel)))]
            elif rng.random() < settings["alternate_probability"]:
                field = "alternate_motion"
        short_frames = settings["short_frames"]
        if (interval.length >= short_frames and settings["short_probability"]
                and rng.random() < settings["short_probability"]):
            count = short_frames
        else:
            count = rounded_window(interval.length, self.config["window"]["max_frames"], 1, rng)
        start = interval.start + int(rng.integers(interval.length - count + 1))
        frames = slice(start, start + count, STRIDE)
        first, second = interval.positions(field)[frames], interval.positions("reference_motion")[frames]
        if not (np.isfinite(first).all() and np.isfinite(second).all()):
            raise ValueError("BABEL alignment requires finite joint positions in both views.")
        return torch.from_numpy(xyz_features(first)), torch.from_numpy(xyz_features(second))


class EpochSampler(Sampler):
    """Deterministic dataset order for each epoch's crop and caption choices."""

    def __init__(self, dataset, config):
        self.dataset = dataset
        self.seed = config["seed"]
        self.shuffle = config["shuffle"]

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        epoch = self.dataset.epoch
        if self.shuffle == "torch":
            order = torch.randperm(len(self), generator=torch.Generator().manual_seed(self.seed + epoch))
        else:
            order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).permutation(len(self))
        return iter(order.tolist())


def collate(rows, *, sort_by_length=False):
    if sort_by_length:
        rows = sorted(rows, key=lambda row: len(row[0]), reverse=True)
    motions, context = zip(*rows)
    padded = pad_sequence(motions, batch_first=True)
    valid = torch.arange(padded.shape[1])[None] < torch.tensor([len(item) for item in motions])[:, None]
    return padded, valid, context


def collate_alignment(rows):
    values, valid, references = collate(rows)
    return values, valid, pad_sequence(references, batch_first=True)


def fit_normalizer(dataset, minimum_std):
    # Population statistics use only valid frames in the training split.
    count, total, squares = 0, 0, 0
    for sequence in dataset.normalization_sequences():
        values = sequence.double()
        count += len(values)
        total = total + values.sum(0)
        squares = squares + values.square().sum(0)
    mean = total / count
    std = (squares / count - mean.square()).clamp_min(0).sqrt().clamp_min(minimum_std)
    return mean.float(), std.float()
