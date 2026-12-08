"""Damped least-squares pose fitting for six spatial control joints."""

import ctypes
from pathlib import Path

import numpy as np

from fms.config import FRAME_DIM, TOKEN_FRAMES
from fms.motion.feedback import update_displacements


def spatial_command(positions, start, length, joints):
    """Represent scheduled XYZ targets with explicit masks on the native frame grid."""
    values = np.zeros((length, FRAME_DIM), dtype=np.float32)
    mask = np.zeros_like(values, dtype=bool)
    heading = np.zeros((length, 2), dtype=np.float32)
    frames = np.arange((-start) % TOKEN_FRAMES, length, TOKEN_FRAMES)
    points = positions[start + frames][:, joints]
    columns = (3 * np.asarray(joints)[:, None] + np.arange(3)).ravel()
    indices = np.ix_(frames, columns)
    values[indices] = points.reshape(len(frames), len(columns))
    mask[indices] = True
    return values, mask, heading, np.zeros_like(heading, dtype=bool)


class PoseProjection:
    def __init__(self, joints, iterations, rms_tolerance, max_target_error):
        self.joints = np.asarray(joints, dtype=np.intc)
        if self.joints.shape != (6,) or len(set(self.joints)) != 6 or not ((0 <= self.joints) & (self.joints < 22)).all():
            raise ValueError("Pose projection requires six distinct joint indices")
        self.iterations = iterations
        self.rms_tolerance = rms_tolerance
        self.max_target_error = max_target_error
        path = Path(__file__).with_name("libpose_projection.so")
        if not path.is_file():
            raise RuntimeError("Build the pose projection library before enabling pose fitting")
        library = ctypes.CDLL(str(path))
        self.solve = library.fit_pose
        self.solve.restype = None
        self.solve.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double]

    def fit(self, pose, target):
        target = np.ascontiguousarray(target, dtype=np.float64)
        self.solve(pose.ctypes.data, target.ctypes.data, self.joints.ctypes.data,
                   self.iterations, self.rms_tolerance)

    def error(self, pose, target):
        return np.linalg.norm(pose[:66].reshape(22, 3)[self.joints] - target, axis=-1).max()

    def __call__(self, motion, history, values, mask, commit):
        known = mask[:, :66].reshape(-1, 22, 3)[:, self.joints].all(axis=(1, 2))
        frames = np.flatnonzero(known)
        if not commit or not len(frames):
            return motion

        point = motion[:, :66].reshape(-1, 22, 3)[:, self.joints].astype(np.float64)
        target = values[:, :66].reshape(-1, 22, 3)[:, self.joints].astype(np.float64)
        residual = np.zeros((len(motion) + 2 * TOKEN_FRAMES, len(self.joints), 3))
        residual[frames + TOKEN_FRAMES] = target[frames] - point[frames]
        phase = frames[0] % TOKEN_FRAMES
        regular = np.all(frames % TOKEN_FRAMES == phase)
        output = np.array(motion, dtype=np.float32, order="C", copy=True)
        previous = history[-1] if len(history) else None

        for frame in range(commit):
            if known[frame]:
                self.fit(output[frame], target[frame])
            elif regular:
                # Interpolate corrections within the adjacent target interval.
                within = (frame - phase) % TOKEN_FRAMES
                left = frame - within + TOKEN_FRAMES
                fraction = within / TOKEN_FRAMES
                correction = (1 - fraction) * residual[left] + fraction * residual[left + TOKEN_FRAMES]
                self.fit(output[frame], point[frame] + correction)

        for frame in frames[frames < commit]:
            seed = output[frame - 1] if frame else previous
            error = self.error(output[frame], target[frame])
            if seed is not None and error >= self.max_target_error:
                alternative = motion[frame].copy()
                alternative[:66] = seed[:66]
                alternative[132:264] = seed[132:264]
                self.fit(alternative, target[frame])
                if self.error(alternative, target[frame]) < error:
                    output[frame] = alternative

        update_displacements(output[:commit + 1], previous)
        return output
