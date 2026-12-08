"""Balanced replay of captioned actions and timed transitions."""

import math

import numpy as np
import torch

from fms.config import FPS, FUTURE_FRAMES, FUTURE_TOKENS, HISTORY_TOKENS, TOKEN_FRAMES
from fms.dfot.denoiser import timing_features
from fms.manifests import instruction_duration
from fms.motion.window_geometry import WindowPlacement
from fms.training import pad_motion, sample_window


class TimedReplayBatches:
    """Visit every replay interval once per epoch and draw one timed window per interval."""

    def __init__(self, records, config, settings, rng):
        self.settings, self.rng = settings, rng
        primary = config["dataset"]
        replay = settings["replay_dataset"]
        self.replay = []
        self.windows = {mode: [] for mode in settings["window_modes"]}
        for record in records:
            dataset = record.data["dataset"]
            if dataset == replay and record.bounds[1] - record.bounds[0] >= FPS + 1:
                self.replay.append(record)
            elif dataset == primary:
                instructions = record.instructions()
                if len(instructions) == 1 and instructions[0]["end"] - instructions[0]["start"] >= 6:
                    self.windows["action"].append((record, instructions))
                if len(instructions) == 2 and instructions[1]["end"] - instructions[1]["start"] >= TOKEN_FRAMES:
                    self.windows["switch"].append((record, instructions))
                    history = instructions[0]["end"] - instructions[0]["start"]
                    minimum = 2 * settings.get("previous_future_tokens", 0) * TOKEN_FRAMES
                    if "paired" in self.windows and history >= minimum:
                        self.windows["paired"].append((record, instructions))
        missing = [mode for mode, windows in self.windows.items() if not windows]
        if missing or not self.replay:
            raise ValueError("Timed replay needs HumanML3D clips and eligible actions and transitions for each window mode.")
        if settings["batch_size"] < 2 or settings["batch_size"] % 2:
            raise ValueError("Timed replay requires an even batch size.")
        self.half_batch = settings["batch_size"] // 2
        self.batches = math.ceil(len(self.replay) / self.half_batch)
        self.order = np.empty(0, dtype=np.int64)
        self.cursor = 0
        self.modes = tuple(self.windows)

    def sample(self):
        if self.cursor == len(self.order):
            self.order = self.rng.permutation(len(self.replay))
            self.cursor = 0
        stop = min(len(self.order), self.cursor + self.half_batch)
        rows = []
        for slot in range(self.cursor, stop):
            mode = self.modes[slot % len(self.modes)]
            pool = self.windows[mode]
            record, instructions = pool[int(self.rng.integers(len(pool)))]
            sample = timed_window(record, instructions, mode, self.settings, self.rng)
            sample["replay"] = False
            rows.append(sample)
            record = self.replay[self.order[slot]]
            sample = sample_window(record, "timing", "timing", self.settings, self.rng)
            sample.update(previous_text="", previous_tokens=0, previous_elapsed=0.,
                          previous_duration=1., replay=True)
            rows.append(sample)
        self.cursor = stop
        return rows


def timed_window(record, instructions, mode, settings, rng):
    current = instructions[-1]
    start, end = current["start"], current["end"]
    previous, previous_tokens, previous_elapsed, previous_duration = "", 0, 0., 1.
    history_start = int(record.data.get("history_start", 0))
    if mode == "action":
        boundary = int(rng.integers(start + TOKEN_FRAMES, end - TOKEN_FRAMES + 1))
    else:
        earlier = instructions[0]
        history_start = earlier["start"]
        boundary = start
        if mode == "paired":
            # Reserve the leading future slots for the earlier annotation.
            # The switch stays aligned to a complete latent group.
            previous_tokens = settings["previous_future_tokens"]
            boundary -= TOKEN_FRAMES * previous_tokens
            previous = earlier["text"]
            previous_onset = earlier.get("clock_start", earlier["start"])
            previous_elapsed = (boundary - previous_onset) / FPS
            previous_duration = (start - previous_onset) / FPS
    available = min(HISTORY_TOKENS, (boundary - history_start) // TOKEN_FRAMES)
    count = min(available, int(rng.choice(settings["history_tokens"], p=settings["history_probabilities"])))
    future = min(FUTURE_FRAMES, end - boundary) // TOKEN_FRAMES * TOKEN_FRAMES
    first = boundary - TOKEN_FRAMES * count
    world = record.motion[first:boundary + future]
    placement = WindowPlacement.from_pose(world[TOKEN_FRAMES * count - 1] if count else None, extrapolate=True)
    return dict(raw=pad_motion(placement.local(world)), length=len(world), count=count,
                text=current["text"], elapsed=(boundary - current.get("clock_start", start)) / FPS,
                duration=instruction_duration(current), previous_text=previous,
                previous_tokens=previous_tokens, previous_elapsed=previous_elapsed,
                previous_duration=previous_duration)


def scheduled_conditioning(batch, dense, text, dropped):
    """Place the switch on the token grid and encode each query with its own instruction."""
    slots = torch.arange(FUTURE_TOKENS, device=dense.device)[None]
    previous = slots < batch["previous_tokens"][:, None]
    earlier = text([caption if not drop else "" for caption, drop in zip(batch["previous_words"], dropped.tolist())])
    words = torch.where(previous[..., None], earlier[:, None], dense[:, None])
    onset = torch.where(previous, batch["previous_elapsed"][:, None], batch["elapsed"][:, None])
    elapsed = onset + (slots + 0.5) * (TOKEN_FRAMES / FPS)
    duration = torch.where(previous, batch["previous_duration"][:, None], batch["duration"][:, None])
    return words, timing_features(elapsed.float(), duration.float())
