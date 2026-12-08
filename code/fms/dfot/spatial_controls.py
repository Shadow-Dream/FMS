"""Sparse and dense training commands in the shared spatial interface."""
import numpy as np
import torch

from fms.config import FRAME_DIM
from fms.motion.rotations import heading_from_sixd


def spatial_targets(frames, points=()):
    """Convert timed spatial target dicts into (values, mask, heading, heading_mask) numpy arrays."""
    values = np.zeros((frames, FRAME_DIM), dtype=np.float32)
    mask = np.zeros((frames, FRAME_DIM), dtype=bool)
    heading = np.zeros((frames, 2), dtype=np.float32)
    heading_mask = np.zeros((frames, 2), dtype=bool)
    for point in points:
        frame, joint = int(point["frame"]), int(point.get("joint", 0))
        axes = np.asarray(point.get("axes", [0, 1, 2]), dtype=int)
        if (not 0 <= frame < frames or not 0 <= joint < 22 or axes.ndim != 1
                or not len(axes) or (axes < 0).any() or (axes > 2).any()):
            raise ValueError("Target time, joint, and axes must lie within the motion")
        if "position" in point:
            position = np.asarray(point["position"], dtype=np.float32)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("Target position must contain three finite XYZ coordinates")
            columns = 3 * joint + axes
            values[frame, columns] = position[axes]
            mask[frame, columns] = True
        if "heading" in point:
            direction = np.asarray(point["heading"], dtype=np.float32)
            if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
                raise ValueError("Target heading must be a finite nonzero XZ direction")
            heading[frame] = direction / np.linalg.norm(direction)
            heading_mask[frame] = True
    return values, mask, heading, heading_mask


def empty_command(batch, device):
    values = torch.zeros(batch, 60, 268, device=device)
    heading = torch.zeros(batch, 60, 2, device=device)
    return values, torch.zeros_like(values, dtype=torch.bool), heading, torch.zeros_like(heading, dtype=torch.bool)


def normalize_command(command, normalizer):
    values, mask, heading, heading_mask = command
    return normalizer.normalize(values).masked_fill(~mask, 0), mask, heading.masked_fill(~heading_mask, 0), heading_mask


def sample_control(raw, lengths, rule, update, *, axes=(0, 1, 2), active_probability=None):
    """Sample control families, constrained feature axes, and valid future target times."""
    values, mask, heading, heading_mask = empty_command(len(raw), raw.device)
    if rule is None:
        return values, mask, heading, heading_mask
    draws = torch.rand(len(raw), device=raw.device)
    devices_axes = torch.tensor(axes, device=raw.device)
    for index, length in enumerate(lengths.tolist()):
        if rule == "scene":
            if index and draws[index] >= 0.8:
                continue
            time = int(torch.randint(length, ()))
            family = int(torch.randint(4, ()))
            if family == 0:
                mask[index, time, devices_axes] = True
                heading_mask[index, time] = True
            elif family == 1:
                joint = int(torch.randint(22, ()))
                if torch.rand(()) < 0.5:
                    joint = int(torch.randint(20, 22, ()))
                mask[index, time, 3 * joint:3 * joint + 3] = True
            elif family == 2:
                mask[index, time, :66] = True
            else:
                joint = int(torch.randint(22, ()))
                mask[index, time, 132 + 6 * joint:138 + 6 * joint] = True
            continue
        if rule == "sparse":
            probability = 0.8 * min(update / 5000, 1) if length > 15 else 0
        else:
            probability = 0.731 if active_probability is None else active_probability
        if draws[index] >= probability:
            continue
        thresholds = torch.tensor([0.25, 0.60, 0.80], device=raw.device)
        family = int(torch.searchsorted(thresholds, torch.rand((), device=raw.device)))
        count = int(torch.randint(1, 5, ())) if family == 3 else 1
        dense = rule == "mixed" and family != 2 and torch.rand(()) < 0.1
        if dense:
            times = torch.arange(length, device=raw.device)
        elif rule == "sparse":
            times = (15 + (length - 16) * torch.rand(count, device=raw.device).sqrt()).round().long().unique()
        else:
            weights = torch.full((length,), 0.75 / length, device=raw.device)
            weights[-1] += 0.25
            times = torch.multinomial(weights, min(count, length), replacement=False)
        if family == 0:
            flags = torch.rand(3, device=raw.device) < 0.65
            flags[0] |= ~flags.any()
            mask[index, times, :3] = flags[0]
            mask[index, times, 66:69] = flags[1]
            heading_mask[index, times] = flags[2]
        elif family == 2:
            channels = slice(0, 66) if torch.rand(()) < 0.5 else slice(132, 264)
            mask[index, times, channels] = True
        else:
            for slots in times.split(1) if family == 3 and not dense else (times,):
                joints = torch.randperm(22, device=raw.device)[:int(torch.randint(1, 5, ()))]
                channels = (3 * joints[:, None] + torch.arange(3, device=raw.device)).flatten()
                mask[index, slots[:, None], channels] = True
            if family == 3:
                mask[index, times, :3] = True
                mask[index, times, 66:69] = True
                heading_mask[index, times] = True
    requested = heading_mask.any(-1)
    if requested.any():
        heading[requested] = heading_from_sixd(raw[requested][:, 132:138])
    return raw.masked_fill(~mask, 0), mask, heading, heading_mask
