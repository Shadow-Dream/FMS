"""Joint features shared by retrieval training and frozen scoring."""

import numpy as np


def xyz(motion):
    if motion.shape[-2:] == (22, 3):
        return motion
    if motion.shape[-1] not in (66, 268):
        raise ValueError("Expected joint positions or a Global-268 sequence.")
    return motion[..., :66].reshape(*motion.shape[:-1], 22, 3)


def articulated_xyz(motion, rest, parents):
    """Decode Global-268 rotations with the dataset's fixed body geometry."""
    import torch

    from fms.motion.rotations import rotation_6d_to_matrix
    from fms.motion.skeleton import forward_kinematics

    values = torch.from_numpy(np.array(motion, dtype=np.float32, copy=True))
    rotation = rotation_6d_to_matrix(values[:, 132:264].reshape(-1, 22, 6), epsilon=1e-12)
    positions, _ = forward_kinematics(values[:, :3], rotation, rest, parents)
    return positions.numpy()


def xyz_features(joints):
    # Center the first pelvis in XZ and use one heading for the full clip.
    value = np.asarray(joints, dtype=np.float64)
    origin = value[0, 0].copy()
    origin[1] = 0
    lateral = 0.5 * ((value[:, 1] - value[:, 2]) + (value[:, 16] - value[:, 17]))
    lateral[:, 1] = 0
    norms = np.linalg.norm(lateral, axis=-1)
    nonzero = np.flatnonzero(norms >= 1e-5)
    rotation = np.eye(3)
    if len(nonzero):
        side = lateral[nonzero[0]] / norms[nonzero[0]]
        x, z = -side[2], side[0]
        rotation = np.array([[z, 0, -x], [0, 1, 0], [x, 0, z]])
    return np.ascontiguousarray(((value - origin) @ rotation.T).reshape(-1, 66), dtype=np.float32)


def pair_features(joints, initial):
    # Express both participants in the original first person's initial frame.
    value = np.asarray(joints, dtype=np.float64)
    initial = np.asarray(initial, dtype=np.float64)
    origin = initial[0, 0].copy()
    origin[1] = 0
    lateral = initial[0, 2] - initial[0, 1]
    lateral[1] = 0
    norm = np.linalg.norm(lateral)
    x, z = (lateral[2] / norm, -lateral[0] / norm) if norm > 1e-8 else (0.0, 1.0)
    rotation = np.array([[z, 0, -x], [0, 1, 0], [x, 0, z]])
    positions = ((value - origin) @ rotation.T).astype(np.float32).reshape(-1, 2, 66)
    displacement = np.zeros_like(positions)
    displacement[:-1] = np.diff(positions, axis=0)
    return np.concatenate((positions, displacement), axis=-1).reshape(-1, 264)
