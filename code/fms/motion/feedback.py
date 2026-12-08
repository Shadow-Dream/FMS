"""Geometric feedback for committed poses and retained motion forecasts."""

import numpy as np

from fms.motion.global268 import CONTACT_HEIGHTS, CONTACT_JOINTS


def update_displacements(motion, previous):
    positions = motion[:, :66]
    motion[0, 66:132] = positions[0] - previous[:66] if previous is not None else 0.
    motion[1:, 66:132] = np.diff(positions, axis=0)


def ground_supported_pose(motion, history, *, lower_toe_contacts=True):
    """Ground the decoded joints and stabilize the planned stance feet."""
    value = motion.copy()
    poses = value[:, :66].reshape(-1, 22, 3)
    poses[..., 1] += np.maximum(0., -poses[..., 1].min(axis=1))[:, None]

    toes = np.asarray(CONTACT_JOINTS)[[1, 3]]
    clearance = CONTACT_HEIGHTS.max()
    contact = np.clip(2 * (value[:, [265, 267]] - .5), 0., 1.)
    height = poses[:, toes, 1]
    near_ground = height <= clearance
    if lower_toe_contacts:
        drop = (contact * np.where(near_ground, height, 0.)).max(axis=1)
        poses[..., 1] -= np.minimum(drop, poses[..., 1].min(axis=1))[:, None]

    previous_pose = history[-1, :66].reshape(22, 3) if len(history) else None
    translation = np.zeros(2, dtype=value.dtype)
    for frame, pose in enumerate(poses):
        pose[:, [0, 2]] += translation
        if previous_pose is not None:
            offset = previous_pose[toes][:, [0, 2]] - pose[toes][:, [0, 2]]
            supported = near_ground[frame] & (previous_pose[toes, 1] <= clearance)
            supported &= np.linalg.norm(offset, axis=-1) <= .001 ** .5
            weight = contact[frame] * supported
            correction = (weight[:, None] * offset).sum(axis=0) / np.maximum(1., weight.sum())
            pose[:, [0, 2]] += correction
            translation += correction
        previous_pose = pose

    update_displacements(value, history[-1] if len(history) else None)
    return value


def retain_forecast(previous, proposal, committed, weight):
    """Keep the unexecuted proposal and mix overlapping forecast frames."""
    future = proposal[committed:]
    shared = min(len(future), len(previous) - committed)
    if weight and shared > 0:
        future = future.copy()
        future[:shared] = weight * previous[committed:committed + shared] + (1 - weight) * future[:shared]
        update_displacements(future, proposal[committed - 1])
    return future
