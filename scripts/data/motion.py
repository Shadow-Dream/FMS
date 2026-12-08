"""Native motion conversion shared by the local reconstruction commands."""

import numpy as np
from scipy.spatial.transform import Rotation


PARENTS = (0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def pose_features(joints, rotations):
    """Store 22 metric positions and row-based 6D rotations."""
    shape = joints.shape[:-2]
    result = np.zeros((*shape, 268), dtype=np.float32)
    result[..., :66] = joints.reshape(*shape, 66)
    result[..., 132:264] = rotations[..., :2, :].reshape(*shape, 132)
    return result


def fill_motion_features(motion):
    """Derive incoming displacements and contacts at a clip boundary."""
    result = np.array(motion, dtype=np.float32, copy=True)
    result[..., 66:132] = 0
    result[1:, ..., 66:132] = np.diff(result[..., :66], axis=0)
    result[..., 264:268] = 0
    feet = result[..., :66].reshape(*result.shape[:-1], 22, 3)[..., [7, 10, 8, 11], :].astype(np.float64)
    motion_sq = (np.diff(feet, axis=0) ** 2).sum(axis=-1)
    result[1:, ..., 264:268] = (motion_sq < 0.001) & (feet[:-1, ..., 1] < [0.12, 0.05, 0.12, 0.05])
    return result


def rotations_from_angles(angles):
    return Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix().reshape(*angles.shape[:-1], 3, 3)


def pose_headings(sixd):
    from prepare_hml import deterministic_heading_directions, rotation_6d_rows_to_matrix

    heading, _, _ = deterministic_heading_directions(rotation_6d_rows_to_matrix(sixd))
    return heading[:, [0, 2]]


def load_rest(model, count):
    with np.load(model, allow_pickle=False) as body:
        joints = body["J_regressor"][:count] @ body["v_template"]
        parents = body["kintree_table"][0, :count].astype(int)
    parents[0] = -1
    return joints, parents


def global_rotations(rotations, parents=PARENTS):
    world = rotations.copy()
    for joint, parent in enumerate(parents[1:], 1):
        world[..., joint, :, :] = world[..., parent, :, :] @ rotations[..., joint, :, :]
    return world


def forward_kinematics(rotations, translation, rest, parents):
    world = global_rotations(rotations, parents)
    positions = np.empty((*rotations.shape[:2], 3), dtype=np.float64)
    positions[:, 0] = rest[0] + translation
    for joint, parent in enumerate(parents[1:], 1):
        positions[:, joint] = positions[:, parent] + world[:, parent] @ (rest[joint] - rest[parent])
    return positions
