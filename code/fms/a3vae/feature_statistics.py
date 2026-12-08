"""Global-268 training moments over valid crops and spatial anchors."""

import numpy as np
import torch

from fms.config import FRAME_DIM, WINDOW_FRAMES
from fms.motion.rotations import (
    deterministic_heading_directions,
    rotation_6d_rows_to_matrix,
)


def _prefix_sum(values):
    zero = np.zeros((1, *values.shape[1:]), dtype=np.float64)
    return np.concatenate((zero, np.cumsum(values, axis=0, dtype=np.float64)))


def _motion_moments(motion, window_frames=WINDOW_FRAMES):
    """Average over legal crops, then over independent anchors and frames."""
    motion = np.asarray(motion, dtype=np.float64)
    if (motion.ndim != 2 or not len(motion) or motion.shape[1] != FRAME_DIM or
            not np.isfinite(motion).all()):
        raise ValueError("Normalization requires finite single-person Global-268 motion")

    frames = len(motion)
    width = min(window_frames, frames)
    starts = frames - width + 1
    index = np.arange(frames)
    first_start = np.maximum(0, index - width + 1)
    end_start = np.minimum(index + 1, starts)
    count = (end_start - first_start) * width

    def anchor_sum(values):
        # Each anchor contributes all frames from its legal crops. Two
        # prefix sums enumerate those contributions without repeated transforms.
        cumulative = _prefix_sum(values)
        windows = cumulative[width:] - cumulative[:-width]
        cumulative = _prefix_sum(windows)
        return cumulative[end_start] - cumulative[first_start]

    first = np.zeros(FRAME_DIM, dtype=np.float64)
    second = np.zeros_like(first)
    root = rotation_6d_rows_to_matrix(motion[:, 132:138])
    forward, _, _ = deterministic_heading_directions(root)
    x, z = forward[:, 0], forward[:, 2]
    yaw = np.zeros((frames, 3, 3), dtype=np.float64)
    yaw[:, 0, 0], yaw[:, 0, 2] = z, -x
    yaw[:, 1, 1] = 1
    yaw[:, 2, 0], yaw[:, 2, 2] = x, z

    def vector_moments(values, origin=None):
        sums = anchor_sum(values)
        cross = anchor_sum(np.einsum("tji,tjk->tjik", values, values))
        if origin is not None:
            cross -= sums[..., :, None] * origin[:, None, None, :]
            cross -= origin[:, None, :, None] * sums[..., None, :]
            cross += count[:, None, None, None] * origin[:, None, :, None] * origin[:, None, None, :]
            sums -= count[:, None, None] * origin[:, None]
        first_moment = np.einsum("tai,tji->ja", yaw, sums)
        second_moment = np.einsum("tai,tjik,tak->ja", yaw, cross, yaw)
        return first_moment.ravel(), second_moment.ravel()

    position = motion[:, :66].reshape(frames, 22, 3)
    origin = position[:, 0].copy()
    origin[:, 1] = 0
    first[:66], second[:66] = vector_moments(position, origin)
    first[66:132], second[66:132] = vector_moments(motion[:, 66:132].reshape(frames, 22, 3))

    root_yaw = yaw[:, :2]
    first[132:138] = np.einsum("tai,tik->ak", root_yaw, anchor_sum(root)).ravel()
    cross = anchor_sum(np.einsum("tik,tjk->tkij", root, root))
    second[132:138] = np.einsum("tai,tkij,taj->ak", root_yaw, cross, root_yaw).ravel()

    # Body rotations and contacts are unchanged under the window transform.
    invariant = motion[:, 138:]
    first[138:] = count @ invariant
    second[138:] = count @ invariant ** 2
    total = starts * width ** 2
    return first / total, second / total


def fit_normalizer(records):
    """Fit fixed means and scales with equal weight per training source."""
    sources = set()
    mean = np.zeros(FRAME_DIM, dtype=np.float64)
    moment = np.zeros_like(mean)
    for record in records:
        if record.data.get("split") != "train":
            continue
        source = (record.folder / record.data["motion"]).resolve()
        if source in sources:
            continue
        sources.add(source)
        source_mean, source_moment = _motion_moments(record.motion)
        mean += source_mean
        moment += source_moment
    if not sources:
        raise ValueError("Expected at least one training motion for normalization")
    mean /= len(sources)
    moment /= len(sources)
    variance = np.maximum(moment - mean ** 2, 1e-16)
    scale = np.sqrt(variance)
    # Use sqrt(mean(variance)) as the shared scale for the 126 body rotation channels.
    scale[138:264] = np.sqrt(variance[138:264].mean())
    return torch.from_numpy(mean.astype(np.float32)), torch.from_numpy(scale.astype(np.float32))
