"""Spatial alignment and position–velocity feedback for motion windows."""

from dataclasses import dataclass

import numpy as np
import torch

from .rotations import deterministic_heading_directions, rotation_6d_rows_to_matrix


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


def fuse_position_velocity(motion, history, weight=0.5):
    """Fuse positions and displacements from the last executed position.

    p_fused[t] = (1 - w) p_hat[t] + w (p_fused[t-1] + v_hat[t]).
    Write back v[t] = p_fused[t] - p_fused[t-1]. Empty history starts at p_hat[0].
    """
    if history.shape[1]:
        last = history[:, -1, :66]
    else:
        last = motion[:, 0, :66]
    positions, velocities = [], []
    for frame in motion.unbind(1):
        position = (1 - weight) * frame[:, :66] + weight * (last + frame[:, 66:132])
        if not positions and not history.shape[1]:
            position = frame[:, :66]
        positions.append(position)
        velocities.append(position - last)
        last = position
    return torch.cat((torch.stack(positions, 1), torch.stack(velocities, 1), motion[..., 132:]), -1)
