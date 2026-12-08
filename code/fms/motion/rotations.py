"""Row-based six-dimensional rotations and root heading extraction."""

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

ROTATION_TOLERANCE = 2e-5


def _rotation_matrices(value):
    rotations = np.asarray(value, dtype=np.float64)
    if rotations.shape[-2:] != (3, 3) or not np.isfinite(rotations).all():
        raise ValueError("Expected finite 3 × 3 rotation matrices")
    grams = rotations.swapaxes(-1, -2) @ rotations
    if not np.allclose(grams, np.eye(3), atol=ROTATION_TOLERANCE, rtol=ROTATION_TOLERANCE):
        raise ValueError("Rotation matrices must be orthonormal")
    if not np.allclose(np.linalg.det(rotations), 1, atol=ROTATION_TOLERANCE, rtol=ROTATION_TOLERANCE):
        raise ValueError("Rotation matrices must have determinant one")
    return rotations


def matrix_to_rotation_6d_rows(matrix):
    """Store the first two rows of each orientation matrix."""
    matrices = _rotation_matrices(matrix)
    return matrices[..., :2, :].reshape(*matrices.shape[:-2], 6)


def rotation_6d_rows_to_matrix(value):
    """Build the rotation rows [e1, e2, e1 × e2] by Gram–Schmidt."""
    encoded = np.asarray(value, dtype=np.float64)
    if encoded.shape[-1:] != (6,) or not np.isfinite(encoded).all():
        raise ValueError("Expected finite rotations with six row coordinates")
    first, second = np.split(encoded, 2, axis=-1)
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if (first_norm < 1e-10).any():
        raise ValueError("Rotation has a degenerate first row")
    first = first / first_norm
    second = second - (first * second).sum(-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if (second_norm < 1e-10).any():
        raise ValueError("Rotation rows are collinear")
    second = second / second_norm
    return np.stack((first, second, np.cross(first, second)), axis=-2)


def deterministic_heading_directions(root_rotations):
    """Return the normalized XZ projection of a root axis for each pose.

    Use the forward axis when its vertical component c satisfies |c| <= 0.5.
    For c > 0.5 use negated up, and for c < -0.5 use up.
    """
    roots = _rotation_matrices(root_rotations)
    if roots.ndim != 3:
        raise ValueError("Expected root rotations with shape [N, 3, 3]")
    forward, upward = roots[..., 2], roots[..., 1]
    vertical = forward[:, 1]
    direction = np.where((vertical > .5)[:, None], -upward,
                         np.where((vertical < -.5)[:, None], upward, forward))
    direction[:, 1] = 0
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    return direction, np.abs(vertical) > .5, vertical


def rotation_6d_to_matrix(rotation: Tensor, *, epsilon: float = 1e-8) -> Tensor:
    """Orthogonalize the stored rows and recover their cross product."""
    if rotation.shape[-1:] != (6,) or not torch.is_floating_point(rotation):
        raise ValueError("Expected floating-point rotations with six row coordinates")
    first, second = rotation.split(3, dim=-1)
    first = first / first.norm(dim=-1, keepdim=True).clamp_min(epsilon)
    second = second - (first * second).sum(dim=-1, keepdim=True) * first
    second = second / second.norm(dim=-1, keepdim=True).clamp_min(epsilon)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-2)


def heading_from_sixd(features):
    shape = features.shape[:-1]
    rotations = rotation_6d_rows_to_matrix(features.detach().cpu().double().numpy().reshape(-1, 6))
    direction, _, _ = deterministic_heading_directions(rotations)
    return torch.as_tensor(direction[:, [0, 2]].reshape(*shape, 2),
                           dtype=features.dtype, device=features.device)


def horizontal_heading(root):
    """Differentiable XZ heading from root rotation matrices."""
    forward, upward = root[..., :, 2], root[..., :, 1]
    vertical = forward[..., 1:2]
    axis = torch.where(vertical > .5, -upward, torch.where(vertical < -.5, upward, forward))
    return F.normalize(axis[..., ::2], dim=-1)
