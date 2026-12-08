"""Decoded geometry and reaction retention for actor–reactor training."""

import torch
from torch.nn import functional as F

from fms.config import FUTURE_FRAMES, LATENT_DIM, TOKEN_FRAMES, WINDOW_FRAMES
from fms.motion.global268 import CONTACT_JOINTS, joint_positions
from fms.motion.rotations import rotation_6d_to_matrix
from fms.motion.skeleton import PARENTS
from fms.motion.window_geometry import fuse_position_velocity


def motion_geometry(codec, future, history, raw, actor, valid, boundary, weights):
    """Supervise the decoded future in the reactor's shared actor coordinate frame."""
    slots = torch.arange(WINDOW_FRAMES // TOKEN_FRAMES, device=raw.device)[None]
    offsets = slots - boundary[:, None]
    past = history[:, slots[0].clamp_max(history.shape[1] - 1)]
    predicted = future.gather(
        1, offsets.clamp(0, future.shape[1] - 1)[..., None].expand(-1, -1, LATENT_DIM))
    latent = torch.where((offsets < 0)[..., None], past, predicted)
    decoded = codec.decode(latent, valid).raw

    rows = torch.arange(len(raw), device=raw.device)
    start = TOKEN_FRAMES * boundary
    index = start[:, None] + torch.arange(FUTURE_FRAMES, device=raw.device)[None]
    frames = index.clamp_max(WINDOW_FRAMES - 1)
    included = valid[rows[:, None], frames] & (index < WINDOW_FRAMES)
    future_motion = decoded[rows[:, None], frames]
    target = raw[rows[:, None], frames]
    observed_actor = actor[rows[:, None], frames]

    has_history = start > 0
    last = raw[rows, (start - 1).clamp_min(0)]
    anchor = torch.where(has_history[:, None], last, future_motion[:, 0])
    # A cold start has no incoming displacement at the first predicted frame.
    first_velocity = future_motion[:, :1, 66:132] * has_history[:, None, None]
    incoming = torch.cat((first_velocity, future_motion[:, 1:, 66:132]), dim=1)
    motion = torch.cat((future_motion[..., :66], incoming, future_motion[..., 132:]), dim=-1)
    fused = fuse_position_velocity(motion, anchor[:, None])
    points, truth, partner = map(joint_positions, (fused, target, observed_actor))
    velocity = fused[..., 66:132].reshape_as(points)
    target_velocity = target[..., 66:132].reshape_as(points)
    consecutive = included & torch.cat((has_history[:, None], included[:, :-1]), dim=1)
    feet = target[..., 264:268] > 0.5

    lengths = (points[..., 1:, :] - points[..., list(PARENTS[1:]), :]).norm(dim=-1)
    target_lengths = (truth[..., 1:, :] - truth[..., list(PARENTS[1:]), :]).norm(dim=-1)
    distances = torch.cdist(points, partner)
    target_distances = torch.cdist(truth, partner)
    nearby = distances.detach() < 1.0
    contact = target_distances < 0.1
    relative_root = (points[..., 0, :] - partner[..., 0, :]) - (truth[..., 0, :] - partner[..., 0, :])

    def facing(sequence):
        root = rotation_6d_to_matrix(sequence[..., 132:138])
        return F.normalize(root[..., [0, 2], 2], dim=-1, eps=1e-6)

    partner_heading = facing(observed_actor)

    def relative_heading(sequence):
        direction = facing(sequence)
        cosine = (direction * partner_heading).sum(dim=-1)
        sine = direction[..., 0] * partner_heading[..., 1] - direction[..., 1] * partner_heading[..., 0]
        return torch.stack((cosine, sine), dim=-1)

    terms = {
        "position": (points - truth).square().mean(dim=(-1, -2)),
        "velocity": (velocity - target_velocity).square().mean(dim=(-1, -2)) * consecutive,
        "bone": (lengths - target_lengths).square().mean(dim=-1),
        "foot": ((velocity[..., list(CONTACT_JOINTS), :].square().mean(dim=-1) * feet).sum(dim=-1)
                 / feet.sum(dim=-1).clamp_min(1)) * consecutive,
        "distance_map": ((distances - target_distances).square() * nearby).sum(dim=(-1, -2))
                        / nearby.sum(dim=(-1, -2)).clamp_min(1),
        "affinity": (distances.square() * contact).sum(dim=(-1, -2)) / contact.sum(dim=(-1, -2)).clamp_min(1),
        "relative_root": relative_root.square().mean(dim=-1),
        "relative_heading": (relative_heading(future_motion) - relative_heading(target)).square().mean(dim=-1),
    }
    # All geometry terms are normalized by the selected rows' valid future frames.
    return sum(weight * terms[name].masked_fill(~included, 0).sum()
               for name, weight in weights.items()) / included.sum().clamp_min(1)


def reaction_retention(prediction, reference, alpha, fraction, command):
    # L_retain = sum(r * chi * (1 - alpha_bar) * mean_d((eps - eps_ref)^2)) / sum(chi).
    # r selects examples without spatial commands. chi weights valid future frames.
    _, known, _, heading_known = command
    uncontrolled = ~(known.any(dim=(1, 2)) | heading_known.any(dim=(1, 2)))
    error = (prediction.float() - reference.float()).square().mean(dim=-1)
    return (error * (1 - alpha) * fraction * uncontrolled[:, None]).sum() / fraction.sum()
