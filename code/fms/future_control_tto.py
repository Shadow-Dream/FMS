"""Future-driven test-time optimization of denoised motion latents."""

from functools import lru_cache
import math

import torch
from torch.nn import functional as F

from fms.motion.global268 import joint_positions, joint_rotation_features
from fms.motion.rotations import horizontal_heading, rotation_6d_to_matrix
from fms.motion.skeleton import (
    PARENTS,
    estimate_bone_lengths,
    estimate_rest,
    forward_kinematics,
    joint_global_rotations,
    retarget_body,
    selected_joint_positions,
)
from fms.motion.window_geometry import fuse_position_velocity

# Per-joint rotation-increment limits in Global-268 joint order.
ROTATION_LIMIT = (
    .0439, .0665, .0665, .0508, .1020, .1020, .0488, .1560, .1560, .0414, .1537,
    .1537, .0644, .0718, .0718, .0521, .0900, .0900, .1539, .1539, .2666, .2666,
)
CLEARANCE_JOINTS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15)
CLEARANCE_RADII = (.12, .08, .08, .10, .065, .065, .10, 0., 0., .10, .08, .10)


@lru_cache(maxsize=48)
def _indices(values, device):
    return torch.tensor(values, dtype=torch.long, device=device)


@lru_cache(maxsize=12)
def _clearance_radii(parents, device, dtype):
    child = _indices(CLEARANCE_JOINTS, device)
    parent = _indices(tuple(max(0, parents[joint]) for joint in CLEARANCE_JOINTS), device)
    radii = torch.zeros(len(parents), device=device, dtype=dtype)
    radii[child] = torch.tensor(CLEARANCE_RADII, device=device, dtype=dtype)
    space = torch.linspace(0, 1, 8, device=device, dtype=dtype)
    points = torch.lerp(radii[parent, None], radii[child, None], space)
    points[_indices((CLEARANCE_JOINTS.index(7), CLEARANCE_JOINTS.index(8)), device)] = 0.
    return points


@lru_cache(maxsize=12)
def _rotation_limits(device, dtype):
    return torch.tensor(ROTATION_LIMIT, device=device, dtype=dtype).square()


@lru_cache(maxsize=30)
def _interpolation_weights(length, device, dtype, weight):
    clock = torch.arange(length, device=device)
    distance = clock[:, None] - clock[None, :]
    return torch.pow(torch.full((), weight, device=device, dtype=dtype), distance.clamp_min(0)).tril()


def _interpolated_joints(raw, history, weight, captured):
    if not captured:
        return joint_positions(fuse_position_velocity(raw, history, weight=weight))
    anchor = history[:, -1:, :66] if history.shape[1] else raw[:, :1, :66]
    drive = (1 - weight) * (raw[..., :66] - anchor) + weight * raw[..., 66:132]
    if not history.shape[1]:
        drive = torch.cat((torch.zeros_like(drive[:, :1]), drive[:, 1:]), 1)
    weights = _interpolation_weights(raw.shape[1], raw.device, raw.dtype, weight)
    return joint_positions(anchor + weights @ drive)


def _incoming(points, history):
    if history.shape[1]:
        previous = torch.cat((history[:, -1:], points[:, :-1]), dim=1)
    else:
        previous = torch.cat((points[:, :1], points[:, :-1]), dim=1)
    return points - previous


def _weighted_mean(error, weight):
    active_error = error.masked_fill(weight == 0, 0)
    return (active_error.square() * weight).sum() / weight.sum().clamp_min(1)


def _near_future_weights(mask, commit):
    # With controls in both intervals, weigh each near coordinate by
    # n_far / n_near so near and later targets have equal total weight.
    near_count, far_count = mask[:, :commit].sum(), mask[:, commit:].sum()
    near_scale = torch.where((near_count > 0) & (far_count > 0), far_count / near_count.clamp_min(1), 1.)
    return torch.cat((mask[:, :commit] * near_scale, mask[:, commit:]), dim=1)


def _balanced(values, commit, *, start=0, valid=None):
    # Average the mean penalty from the next commitment and the mean from later frames.
    split = min(max(commit - start, 0), values.shape[1])
    near, future = values[:, :split], values[:, split:]
    if valid is not None:
        near_valid, future_valid = valid[:, :split], valid[:, split:]
        near_sum = near.masked_fill(~near_valid, 0).sum() / near_valid.sum().clamp_min(1)
        future_sum = future.masked_fill(~future_valid, 0).sum() / future_valid.sum().clamp_min(1)
        return .5 * (near_sum + future_sum)
    return .5 * (near.sum() / max(1, near.numel()) + future.sum() / max(1, future.numel()))


def _humanml_objective(history, position, target, mask, commit, length, rest, parents, reference, valid=None):
    """Match controlled FK joints and edges and regularize geometry and temporal changes."""
    histories = joint_positions(history[:, -2:])
    rest_ids = _indices(tuple(parents[1:]), rest.device)
    bone_scale = (rest[1:] - rest[rest_ids]).square().sum(-1).mean()
    weights = _near_future_weights(mask[:, :length], commit).to(history.dtype)
    edge_weights = torch.minimum(weights[..., 1:, :], weights[..., rest_ids, :])
    reference = reference[:, :length]
    reference_count = reference.shape[1]
    plan_start = int(histories.shape[1] < 2)
    incoming = _incoming(reference, histories)
    if histories.shape[1] == 2:
        first = histories[:, 1:2] - histories[:, :1]
        incoming = torch.cat((first, incoming[:, 1:]), dim=1)
    history_rotations = joint_global_rotations(rotation_6d_to_matrix(joint_rotation_features(history[:, -2:])), parents)
    acceleration_start = 2 - histories.shape[1]
    limits = _rotation_limits(history.device, history.dtype)

    def objective(latent):
        raw, interpolated = position(latent)
        rotation_features = joint_rotation_features(raw[:, :length])
        joints, rotations = forward_kinematics(
            interpolated[:, :length, 0], rotation_6d_to_matrix(rotation_features), rest, parents
        )
        error = joints - target[:, :length]
        point = _weighted_mean(error, weights)
        edge = _weighted_mean(error[..., 1:, :] - error[..., rest_ids, :], edge_weights)

        ground = _balanced((-joints[..., 1]).clamp_min(0).square().mean(-1), commit)
        consistency = (joints[..., 1:, :] - interpolated[:, :length, 1:, :]).square().mean((-1, -2))
        head = _balanced(consistency, commit)
        plan_error = (_incoming(joints, histories)[:, plan_start:reference_count] - incoming[:, plan_start:])
        plan_valid = None if valid is None else valid[:, plan_start:]
        plan = _balanced(plan_error.square().mean((-1, -2)), commit, start=plan_start, valid=plan_valid)

        trajectory = torch.cat((histories[..., 0, :], joints[..., 0, :]), dim=1)
        root_difference = torch.diff(trajectory, n=2, dim=1)
        acceleration = (root_difference.square().sum(-1) - .0262**2).clamp_min(0)
        root_acc = _balanced(acceleration, commit, start=acceleration_start)

        first, second = rotation_features[..., :3], rotation_features[..., 3:]
        basis_error = ((first.square().sum(-1) - 1).square() +
                       (second.square().sum(-1) - 1).square() +
                       2 * (first * second).sum(-1).square())
        basis = bone_scale * _balanced(basis_error.mean(-1), commit)
        rotations = torch.cat((history_rotations, rotations), dim=1)
        increments = rotations[:, :-1].transpose(-1, -2) @ rotations[:, 1:]
        rotation_change = torch.diff(increments, dim=1).square().mean((-1, -2))
        rot_acc = bone_scale * _balanced(
            (rotation_change - limits).clamp_min(0).mean(-1), commit, start=acceleration_start
        )
        return point + edge + basis + ground + .1 * head + plan + 9 * root_acc + 81 * rot_acc

    return objective


def _babel_objective(position, target, mask, heading, heading_mask):
    """Match supplied coordinates throughout the future window."""
    def objective(latent):
        raw, points = position(latent)
        roots = rotation_6d_to_matrix(raw[..., 132:138])
        return (_weighted_mean(points - target, mask) +
                .25 * _weighted_mean(horizontal_heading(roots) - heading, heading_mask))

    return objective


def _samp_objective(position, history, initial_points, target, mask, commit, bone_lengths, parents):
    """Match the SAMP pelvis path while preserving bone lengths, pose, and planted feet."""
    history_points = joint_positions(history)
    weights = _near_future_weights(mask[..., 0, :], commit).to(history.dtype)
    valid_root = mask[..., 0, :].all(dim=-1)
    root_motion = torch.diff(target[..., 0, :], dim=1)
    root_motion = torch.cat((root_motion[:, :1], root_motion), dim=1)
    root_valid = valid_root[:, 1:] & valid_root[:, :-1]
    root_valid = torch.cat((root_valid[:, :1], root_valid), dim=1)
    feet = _indices((10, 11), target.device)
    bone_parents = _indices(tuple(parents[1:]), target.device)
    initial_feet = initial_points.index_select(-2, feet)
    last_feet = history_points.index_select(-2, feet)
    initial_previous = torch.cat(
        (last_feet[:, -1:] if last_feet.shape[1] else initial_feet[:, :1], initial_feet[:, :-1]), dim=1
    )
    planted = ((initial_feet[..., 1] < .05) & (initial_previous[..., 1] < .05) &
               ((initial_feet - initial_previous)[..., ::2].norm(dim=-1) < .025))
    relative_pose = initial_points - initial_points[..., :1, :]

    def objective(latent):
        _, points = position(latent)
        displacement = _incoming(points, history_points)
        control = _weighted_mean(points[..., 0, :] - target[..., 0, :], weights)
        bones = (points[..., 1:, :] - points.index_select(-2, bone_parents)).norm(dim=-1)
        bone = _balanced((bones - bone_lengths).square().mean(-1), commit)
        floor = _balanced((-.005 - points[..., 1]).clamp_min(0).square().mean(-1), commit)
        horizontal_speed = displacement.index_select(-2, feet)[..., ::2].square().sum(-1)
        slide = _balanced((planted * horizontal_speed).mean(-1), commit)
        root = _balanced(root_valid * (displacement[..., 0, :] - root_motion).square().mean(-1), commit)
        pose = _balanced((points - points[..., :1, :] - relative_pose).square().mean((-1, -2)), commit)
        return control + 10 * bone + 50 * floor + 40 * slide + 30 * root + pose

    return objective


def _scene_penetration(points, history, commit, parents, query, voxel_size):
    # Sample eight points per bone at four times between consecutive poses.
    # Average the eight worst violations per executed frame and take the frame maximum.
    child = _indices(CLEARANCE_JOINTS, points.device)
    parent = _indices(tuple(max(0, parents[joint]) for joint in CLEARANCE_JOINTS), points.device)
    current = points[:, :commit]
    previous = torch.cat((history[:, -1:] if history.shape[1] else current[:, :1], current[:, :-1]), dim=1)
    space = torch.linspace(0, 1, 8, device=points.device, dtype=points.dtype)
    time = torch.arange(1, 5, device=points.device, dtype=points.dtype) / 4
    parent_now, child_now = current[..., parent, :], current[..., child, :]
    parent_previous, child_previous = previous[..., parent, :], previous[..., child, :]
    body_now = torch.lerp(parent_now[..., None, :], child_now[..., None, :], space[:, None])
    body_previous = torch.lerp(parent_previous[..., None, :], child_previous[..., None, :], space[:, None])
    swept = torch.lerp(body_previous[..., None, :], body_now[..., None, :], time[:, None])

    radius = _clearance_radii(tuple(parents), points.device, points.dtype)
    violation = (radius[..., None] - query(swept) - voxel_size).clamp_min(0).square()
    return violation.flatten(-3).topk(8, dim=-1).values.mean(-1).max()


def _scene_objective(position, history, initial, initial_points, command, rest, parents, length,
                     commit, root_weight, scene_weight, clearance, selected):
    """Penalize active joint-control errors, latent displacement, and scene penetration."""
    values, mask, heading, heading_mask = (value[:, :length] for value in command)
    target_positions = joint_positions(values)
    target_displacement = values[..., 66:132].unflatten(-1, (22, 3))
    target_rotations = rotation_6d_to_matrix(joint_rotation_features(values))
    rotation_mask = joint_rotation_features(mask).all(-1)
    heading_times = heading_mask.any(-1)
    def joint_geometry(pelvis, rotations):
        if selected is None:
            return forward_kinematics(pelvis, rotations, rest, parents)[0]
        return selected_joint_positions(pelvis, rotations, rest, parents, selected)

    history_points = joint_positions(history[:, -1:])
    if history_points.shape[1]:
        # The last executed articulated pose anchors displacement and swept clearance.
        history_rotations = rotation_6d_to_matrix(joint_rotation_features(history[:, -1:]))
        history_points = joint_geometry(history_points[..., 0, :], history_rotations)
    query, voxel_size = (None, None)
    if clearance is not None:
        query, voxel_size = clearance if isinstance(clearance, tuple) else (clearance, clearance.voxel_size)
        voxel_size = torch.as_tensor(voxel_size, device=values.device, dtype=values.dtype).max()

    def objective(latent):
        raw, points = position(latent)
        rotations = rotation_6d_to_matrix(joint_rotation_features(raw[:, :length]))
        joints = joint_geometry(points[:, :length, 0], rotations)
        positional = _weighted_mean(joints - target_positions, joint_positions(mask))
        displacement = _weighted_mean(_incoming(joints, history_points) - target_displacement,
                                      mask[..., 66:132].unflatten(-1, (22, 3)))
        angles = ((rotations - target_rotations).square().mean((-1, -2)) * rotation_mask).sum()
        angles = angles / rotation_mask.sum().clamp_min(1)
        directions = (horizontal_heading(rotations[..., 0, :, :]) - heading).square().sum(-1)
        directions = (directions * heading_times).sum() / heading_times.sum().clamp_min(1)
        proximity = (latent - initial).square().mean()
        loss = 10 * positional + 600 * displacement + 20 * angles + .1 * directions + .01 * proximity
        if root_weight:
            loss = loss + root_weight * (points[:, :length, 0] - initial_points[:, :length, 0]).square().mean()
        if scene_weight and query is not None:
            loss = loss + scene_weight * _scene_penetration(joints, history_points, commit, parents, query, voxel_size)
        return loss

    return objective


@torch.enable_grad()
def refine_future(initial, carried, decode, command, history, settings, *, length, commit, update,
           rest=None, parents=None, clearance=None, carried_motion=None, bone_lengths=None, blend=.5,
           replay=None, history_latents=None, check_interrupt=None, selected_joints=None):
    """Optimize one two-second future. All poses and controls share the window frame.

    decode returns physical motion channels before position–velocity interpolation.
    carried supplies the posterior means of only the retained future tokens.
    carried_motion is the corresponding aligned, interpolated position reference.
    """
    if not settings or not length:
        return initial
    steps = settings.get("initial_steps", settings["steps"]) if update == 0 else settings["steps"]
    if not steps:
        return initial
    family, geometry = settings["objective"], settings["geometry"]
    values, mask, heading, heading_mask = command
    valid = torch.arange(values.shape[1], device=values.device)[None, :, None] < length
    mask, heading_mask = mask & valid, heading_mask & valid
    positional = mask[..., :3] if family == "pose" else mask[..., :66]
    active = positional.any()
    if family == "scene":
        active = mask[..., :264].any() | heading_mask.any()
        active = active | bool(settings.get("scene_weight", 0) and clearance is not None)
    if family == "motion" and geometry in ("xyz", "retargeted_xyz"):
        active = active | heading_mask.any()
    if not active:
        return initial

    if replay is not None:
        if family == "motion" and geometry == "fk" and rest is None:
            rest = estimate_rest(history.to(torch.float64), parents or PARENTS)
        if family == "pose" and bone_lengths is None:
            bone_lengths = estimate_bone_lengths(history.to(torch.float64), parents or PARENTS)
        retained_frames = None
        if family == "motion" and geometry == "fk":
            count = 0 if carried_motion is None else carried_motion.shape[1]
            retained_frames = initial.new_full((), count, dtype=torch.long)
            carried = F.pad(carried, (0, 0, 0, initial.shape[1] - carried.shape[1]))
            if carried_motion is None:
                carried_motion = history.new_zeros((len(history), length, history.shape[-1]))
            else:
                carried_motion = F.pad(carried_motion, (0, 0, 0, length - count))
        else:
            carried, carried_motion = None, None
        return replay(initial, carried, (values, mask, heading, heading_mask), history,
                      rest, clearance, carried_motion, bone_lengths, history_latents, retained_frames, steps, selected_joints,
                      check_interrupt=check_interrupt)
    return solve_future(initial, carried, decode, (values, mask, heading, heading_mask), history,
                        settings, length=length, commit=commit, steps=steps, rest=rest, parents=parents,
                        clearance=clearance, carried_motion=carried_motion, bone_lengths=bone_lengths,
                        blend=blend, check_interrupt=check_interrupt)


@torch.enable_grad()
def solve_future(initial, carried, decode, command, history, settings, *, length, commit, steps,
                 rest, parents, clearance, carried_motion, bone_lengths, blend=.5, captured=False,
                 retained_frames=None, capture_boundary=None, selected_joints=None, check_interrupt=None):
    """Solve a fixed horizon with the current optimizer and execution geometry."""
    values, mask, heading, heading_mask = command
    family, geometry = settings["objective"], settings["geometry"]
    parents = PARENTS if parents is None else tuple(int(parent) for parent in parents)
    commit = min(commit, length)
    initial = initial.detach()
    dtype = torch.float64 if family != "scene" and (geometry == "fk" or family == "pose") else initial.dtype
    values, heading, history = (tensor.detach().to(dtype) for tensor in (values, heading, history))
    retarget_offsets = None
    if family == "motion" and geometry == "retargeted_xyz":
        if rest is None:
            raise ValueError("Retargeted coordinates require a rest skeleton")
        rest = rest.to(device=history.device, dtype=torch.float64)
        retarget_offsets = rest - rest.index_select(0, _indices(parents, history.device))
    elif rest is not None:
        rest = rest.to(history)
    target, joint_mask = joint_positions(values), joint_positions(mask)

    if captured and family == "scene" and settings["root_weight"]:
        from fms.motion.cuda_position_fusion import fuse_positions

    def position(latent):
        raw = decode(latent).to(dtype)
        if captured and family == "scene" and settings["root_weight"]:
            return raw, joint_positions(fuse_positions(raw, history, blend))
        joints = _interpolated_joints(raw, history, blend, captured)
        if retarget_offsets is not None:
            joints = retarget_body(joints, joint_rotation_features(raw), retarget_offsets, parents)
        return raw, joints

    with torch.no_grad():
        needs_pose_reference = family == "pose" or family == "motion" and geometry == "fk"
        if needs_pose_reference or family == "scene" and settings["root_weight"]:
            _, points = position(initial)
        else:
            points = None
        if family == "motion" and geometry == "fk":
            if rest is None:
                observed = history if history.shape[1] else decode(initial)[:, :length].to(dtype)
                rest = estimate_rest(observed, parents)
            mixed, valid = None, None
            reference = points
            if retained_frames is not None:
                has_reference = retained_frames > 0
                frame_count = torch.where(has_reference, retained_frames, length)
                valid = torch.arange(length, device=initial.device)[None] < frame_count
                token = torch.arange(initial.shape[1], device=initial.device)
                mixed = torch.where((token * 3 < retained_frames)[None, :, None], carried, initial)
                reference = torch.where(has_reference, joint_positions(carried_motion.to(history)), points)
            else:
                if carried is not None and carried.shape[1]:
                    mixed = torch.cat((carried, initial[:, carried.shape[1]:]), dim=1)
                if carried_motion is not None and carried_motion.shape[1]:
                    reference = joint_positions(carried_motion.to(history))
                elif mixed is not None:
                    reference = position(mixed)[1][:, :carried.shape[1] * 3]
            objective = _humanml_objective(history, position, target, joint_mask, commit, length, rest, parents,
                                           reference, valid=valid)
            if mixed is not None:
                initial = torch.where(objective(mixed) < objective(initial), mixed, initial)
        elif family == "motion":
            objective = _babel_objective(position, target, joint_mask, heading, heading_mask)
        elif family == "pose":
            if bone_lengths is None:
                bone_lengths = (estimate_bone_lengths(history, parents) if history.shape[1] else
                                estimate_bone_lengths(decode(initial)[:, :length].to(dtype), parents))
            objective = _samp_objective(position, history, points, target, joint_mask, commit,
                                        bone_lengths.to(history), parents)
        else:
            objective = _scene_objective(position, history, initial, points, (values, mask, heading, heading_mask),
                                         rest, parents, length, commit, settings["root_weight"],
                                         settings["scene_weight"], clearance, selected_joints)

    # Update only future latents through the fixed decoder. Scene objectives
    # return the final iterate, and other objectives retain the best iterate including the start.
    latent = initial.clone().requires_grad_(True)
    rate = settings["learning_rate"]
    scene_objective = family == "scene"
    betas = (.9, .999) if scene_objective else (.5, .9)
    decay = 0. if scene_objective else 1e-6
    if captured:
        # The eager optimizer computes bias correction from a CPU counter.
        # Unrolling records those same scalars and resets the GPU moments on replay.
        adam = torch.optim._functional.adam if scene_objective else torch.optim._functional.adamw
        exp_avg, exp_avg_sq = torch.zeros_like(latent), torch.zeros_like(latent)
        step = torch.zeros((), device="cpu")
    else:
        optimizer_class = torch.optim.Adam if scene_objective else torch.optim.AdamW
        optimizer = optimizer_class([latent], lr=rate, betas=betas, eps=1e-8, weight_decay=decay)
    radius = settings.get("projection")
    if radius is not None:
        # Set an L2 projection radius for each token relative to its initial norm.
        radius = radius * initial.norm(dim=-1, keepdim=True)
    best, best_loss = initial, initial.new_full((), float("inf"))
    interval = settings.get("graph_step_interval", 3)
    for iteration in range(steps):
        if capture_boundary is not None and iteration % interval == 0:
            capture_boundary()
        lr = rate * .5 * (1 + math.cos(math.pi * iteration / steps)) if settings.get("cosine") else rate
        loss = objective(latent)
        if not scene_objective:
            better = loss.detach() < best_loss
            best = torch.where(better, latent.detach(), best)
            best_loss = torch.where(better, loss.detach(), best_loss)
        gradient = torch.autograd.grad(loss, latent)[0]
        if captured:
            with torch.no_grad():
                adam([latent], [gradient], [exp_avg], [exp_avg_sq], [], [step],
                     amsgrad=False, beta1=betas[0], beta2=betas[1], lr=lr,
                     weight_decay=decay, eps=1e-8, maximize=False)
        else:
            optimizer.param_groups[0]["lr"] = lr
            latent.grad = gradient
            optimizer.step()
        if radius is not None:
            with torch.no_grad():
                delta = latent - initial
                scale = (radius / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
                latent.copy_(initial + delta * scale)
        completed = iteration + 1
        if check_interrupt is not None and (completed % interval == 0 or completed == steps):
            if initial.is_cuda:
                torch.cuda.current_stream(initial.device).synchronize()
            check_interrupt()
    with torch.no_grad():
        if family == "scene":
            return latent.detach()
        return torch.where(objective(latent) < best_loss, latent, best)
