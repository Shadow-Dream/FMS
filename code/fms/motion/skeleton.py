"""The 22-joint skeleton and forward kinematics shared by all motion tasks."""

import numpy as np
import torch
from torch.nn.functional import pad

from .feedback import update_displacements
from .global268 import joint_positions, joint_rotation_features
from .rotations import rotation_6d_rows_to_matrix, rotation_6d_to_matrix

PARENTS = (0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def joint_global_rotations(local_rotations, parents):
    """Compose local rotations in the coordinate frame of the root."""
    rotations = [local_rotations[..., 0, :, :]]
    for joint, parent in enumerate(parents[1:], 1):
        rotations.append(rotations[parent] @ local_rotations[..., joint, :, :])
    return torch.stack(rotations, dim=-3)


def forward_kinematics(pelvis, local_rotations, rest, parents):
    """Use the fused pelvis as root and compute x_j = x_parent + R_parent d_j."""
    rotations = joint_global_rotations(local_rotations, parents)
    joints = [pelvis]
    for joint, parent in enumerate(parents[1:], 1):
        offset = (rotations[..., parent, :, :] @ (rest[joint] - rest[parent])[..., None]).squeeze(-1)
        joints.append(joints[parent] + offset)
    return torch.stack(joints, dim=-2), rotations


def selected_joint_positions(pelvis, local_rotations, rest, parents, selected):
    """Compute the FK paths needed by a masked objective and leave the other rows zero."""
    required = set(selected)
    for joint in reversed(range(1, len(parents))):
        if joint in required:
            required.add(parents[joint])
    rotation_joints = {parents[joint] for joint in required if joint > 0}
    rotations = {0: local_rotations[..., 0, :, :]}
    for joint in sorted(rotation_joints - {0}):
        rotations[joint] = rotations[parents[joint]] @ local_rotations[..., joint, :, :]
    zero_rotation = torch.zeros_like(rotations[0])
    frame = torch.stack([rotations.get(joint, zero_rotation) for joint in range(len(parents))], dim=-3)
    joints = {0: pelvis}
    for joint in sorted(required - {0}):
        parent = parents[joint]
        offset = (frame[..., parent, :, :] @ (rest[joint] - rest[parent])[..., None]).squeeze(-1)
        joints[joint] = joints[parent] + offset
    zero = torch.zeros_like(pelvis)
    return torch.stack([joints.get(joint, zero) for joint in range(len(parents))], dim=-2)


def rest_from_offsets(offsets, parents=PARENTS):
    """Accumulate parent-relative bone offsets in the rest coordinate frame."""
    rest = [offsets[0]]
    for joint, parent in enumerate(parents[1:], 1):
        rest.append(rest[parent] + offsets[joint])
    return torch.stack(rest)


def _valid_rotations(features):
    matrices = rotation_6d_to_matrix(features)
    valid = (torch.linalg.det(matrices) - 1).abs() <= 1e-3
    identity = torch.eye(3, dtype=matrices.dtype, device=matrices.device)
    return torch.where(valid[..., None, None], matrices, identity)


def retarget_body(positions, rotation_features, offsets, parents=PARENTS):
    """Retarget decoded joint directions to the fixed body and floor."""
    rotations = _valid_rotations(rotation_features)
    rotations = _valid_rotations(rotations[..., :2, :].flatten(-2).float()).double()
    world = joint_global_rotations(rotations, parents)
    lengths = offsets.norm(dim=-1).to(positions)
    joints = (4, 7, 5, 8)
    thigh_shin = [(positions[..., joint, :] - positions[..., parents[joint], :]).norm(dim=-1)
                  for joint in joints]
    source = .5 * sum(thigh_shin)
    target = .5 * sum(lengths[joint] for joint in joints)
    height = positions[..., 0, 1] * (target / source.clamp_min(1e-4) - 1.)
    points = positions + pad(height[..., None, None], (1, 1))

    corrected = [points[..., 0, :]]
    for joint, parent in enumerate(parents[1:], 1):
        rigid = (world[..., parent, :, :] @ offsets[joint].double()[..., None]).squeeze(-1).to(positions)
        if joint in (1, 2):
            vector = rigid
        else:
            decoded = points[..., joint, :] - points[..., parent, :]
            length = decoded.norm(dim=-1, keepdim=True)
            vector = torch.where(length > 1e-8, decoded / length.clamp_min(1e-8) * lengths[joint], rigid)
        corrected.append(corrected[parent] + vector)
    body = torch.stack(corrected, dim=-2)
    height = body[..., 1].min(-1).values
    return body + pad((-height).clamp_min(0.)[..., None, None], (1, 1))


def _numpy_global_rotations(local, parents):
    rotations = local.copy()
    for joint, parent in enumerate(parents[1:], 1):
        rotations[:, joint] = rotations[:, parent] @ local[:, joint]
    return rotations


def _turn_to_direction(prediction, reference, direction):
    initial = np.einsum("tsij,sj->tsi", prediction, reference)
    axis = np.cross(initial, direction)
    cosine = np.clip((initial * direction).sum(-1), -1., 1.)
    identity = np.eye(3)
    skew = np.cross(axis[..., None, :], identity).swapaxes(-1, -2)
    turn = identity + skew + (skew @ skew) / np.maximum(1. + cosine, 1e-8)[..., None, None]

    # Choose a perpendicular axis in the rest frame for the opposite direction.
    perpendicular = np.cross(reference, identity[np.abs(reference).argmin(-1)])
    perpendicular /= np.linalg.norm(perpendicular, axis=-1, keepdims=True)
    axis = np.einsum("tsij,sj->tsi", prediction, perpendicular)
    half_turn = 2. * axis[..., :, None] * axis[..., None, :] - identity
    return np.where((cosine < -1. + 1e-8)[..., None, None], half_turn, turn) @ prediction


def fit_pose_rotations(motion, offsets, parents=PARENTS):
    """Fit orientation channels to executed bones while retaining root orientation and twist."""
    children = [tuple(j for j in range(1, len(parents)) if parents[j] == joint)
                for joint in range(len(parents))]
    singles = [joint for joint in range(1, len(parents)) if len(children[joint]) == 1]
    branches = [joint for joint in range(1, len(parents)) if len(children[joint]) > 1]
    offsets = np.asarray(offsets, dtype=np.float64)
    lengths = np.linalg.norm(offsets, axis=-1)
    local = rotation_6d_rows_to_matrix(motion[:, 132:264].reshape(-1, len(parents), 6))
    world = _numpy_global_rotations(local, parents)
    points = motion[:, :66].astype(np.float64).reshape(-1, len(parents), 3)
    bones = points - points[:, list(parents)]
    magnitude = np.linalg.norm(bones, axis=-1, keepdims=True)
    unit = bones / magnitude.clip(1e-8)
    fitted = world.copy()

    child = [children[joint][0] for joint in singles]
    fitted[:, singles] = _turn_to_direction(world[:, singles], offsets[child] / lengths[child, None],
                                           unit[:, child])
    for joint in branches:
        child = list(children[joint])
        desired = unit[:, child] * lengths[child, None]
        covariance = np.einsum("tji,jk->tik", desired, offsets[child])
        covariance += 1e-6 * np.square(lengths[child]).sum() * world[:, joint]
        left, _, right = np.linalg.svd(covariance, full_matrices=False)
        left[:, :, -1] *= np.where(np.linalg.det(left @ right) >= 0., 1., -1.)[:, None]
        fitted[:, joint] = left @ right
    for joint, parent in enumerate(parents[1:], 1):
        if children[joint]:
            local[:, joint] = fitted[:, parent].swapaxes(-1, -2) @ fitted[:, joint]
    return local[..., :2, :].reshape(len(motion), -1)


@torch.no_grad()
def retarget_motion(motion, history, offsets, commit, parents=PARENTS):
    """Prepare the decoded future and align the orientations of its leading frames."""
    value = motion.copy()
    tensor = torch.from_numpy(value)
    points = retarget_body(joint_positions(tensor), joint_rotation_features(tensor), offsets, parents)
    value[:, :66] = points.reshape(len(value), -1).numpy()
    value[:commit, 132:264] = fit_pose_rotations(value[:commit], offsets, parents)
    update_displacements(value, history[-1] if len(history) else None)
    return value


def estimate_rest(prefix, parents=PARENTS):
    """Fit parent-frame offsets by taking the componentwise median over observed poses."""
    if prefix.ndim == 2:
        prefix = prefix.unsqueeze(0)
    rotations = joint_global_rotations(rotation_6d_to_matrix(joint_rotation_features(prefix)), parents)
    positions = joint_positions(prefix)
    offsets = positions[..., 1:, :] - positions[..., list(parents[1:]), :]
    inverse_parent = rotations[..., list(parents[1:]), :, :].transpose(-1, -2)
    local = (inverse_parent @ offsets[..., None]).squeeze(-1)
    median = torch.quantile(local.flatten(0, 1), .5, dim=0)
    rest = [positions.new_zeros(3)]
    for joint, parent in enumerate(parents[1:], 1):
        rest.append(rest[parent] + median[joint - 1])
    return torch.stack(rest)


def estimate_bone_lengths(prefix, parents=PARENTS):
    """Measure SAMP bone lengths in the observed initialization."""
    offsets = joint_positions(prefix)[..., 1:, :] - joint_positions(prefix)[..., list(parents[1:]), :]
    return torch.quantile(offsets.norm(dim=-1).reshape(-1, len(parents) - 1), .5, dim=0)


def constrain_bones_and_ground(motion, history, offsets, parents=PARENTS):
    """Project BABEL joint positions to fixed bone lengths and lift them above ground."""
    result = np.array(motion, copy=True)
    if not len(result):
        return result
    points = np.asarray(motion[:, :66], dtype=np.float64).reshape(-1, 22, 3)
    offsets = np.asarray(offsets, dtype=np.float64)
    length = np.linalg.norm(offsets, axis=-1)
    rows = motion[:, 132:264].astype(np.float64).reshape(-1, 22, 2, 3)
    first = rows[..., 0, :]
    first = first / np.linalg.norm(first, axis=-1, keepdims=True).clip(1e-8)
    second = rows[..., 1, :] - (first * rows[..., 1, :]).sum(-1, keepdims=True) * first
    second = second / np.linalg.norm(second, axis=-1, keepdims=True).clip(1e-8)
    local = np.stack((first, second, np.cross(first, second)), axis=-2)
    local = np.where((np.abs(np.linalg.det(local) - 1) <= 1e-3)[..., None, None], local, np.eye(3))

    corrected = points.copy()
    rotation = [local[:, 0]]
    for joint, parent in enumerate(parents[1:], 1):
        rotation.append(rotation[parent] @ local[:, joint])
        vector = points[:, joint] - points[:, parent]
        norm = np.linalg.norm(vector, axis=-1, keepdims=True)
        fallback = rotation[parent] @ offsets[joint]
        bone = np.where(norm > 1e-8, vector * length[joint] / norm.clip(1e-8), fallback)
        corrected[:, joint] = corrected[:, parent] + bone

    # A common vertical lift preserves pelvis XZ and every corrected bone.
    corrected[..., 1] += np.maximum(0., -corrected[..., 1].min(axis=1))[:, None]
    result[:, :66] = corrected.reshape(-1, 66)
    result[1:, 66:132] = np.diff(result[:, :66], axis=0)
    result[0, 66:132] = result[0, :66] - history[-1, :66] if len(history) else 0.
    return result
