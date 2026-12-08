"""Global-268 joint positions, incoming displacements, rotations, and contacts."""

import numpy as np

from fms.config import FPS

from .rotations import matrix_to_rotation_6d_rows

CONTACT_JOINTS = (7, 10, 8, 11)
CONTACT_HEIGHTS = np.array((0.12, 0.05, 0.12, 0.05))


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


def joint_positions(raw):
    return raw[..., :66].unflatten(-1, (22, 3))


def joint_rotation_features(raw):
    return raw[..., 132:264].unflatten(-1, (22, 6))
