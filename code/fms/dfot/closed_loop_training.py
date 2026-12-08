"""Self-forcing adaptation of the timed controllable denoiser."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from fms.config import FPS, ROOT, TOKEN_FRAMES
from fms.config import FUTURE_TOKENS as FUTURE, HISTORY_TOKENS as HISTORY, WINDOW_FRAMES as FRAMES
from fms.dfot.denoiser import instruction_timing
from fms.dfot.spatial_controls import empty_command, normalize_command, sample_control
from fms.dfot.token_diffusion import sampling_levels
from fms.manifests import instruction_duration
from fms.motion.feedback import retain_forecast
from fms.motion.global268 import CONTACT_HEIGHTS, CONTACT_JOINTS, encode_global268
from fms.motion.rotations import rotation_6d_rows_to_matrix
from fms.motion.window_geometry import WindowPlacement, fuse_position_velocity
from fms.training import latent_parts, pad_motion


def _match_leg_lengths(points, offsets):
    from fms.motion.skeleton import PARENTS

    toes = [10, 11]
    foot_height = points[..., toes, 1].min(axis=-1)
    lengths = np.linalg.norm(offsets, axis=-1)
    for toe in toes:
        ankle = PARENTS[toe]
        knee = PARENTS[ankle]
        hip = PARENTS[knee]
        thigh = points[..., knee, :] - points[..., hip, :]
        shin = points[..., ankle, :] - points[..., knee, :]
        thigh_length = np.linalg.norm(thigh, axis=-1, keepdims=True)
        shin_length = np.linalg.norm(shin, axis=-1, keepdims=True)
        thigh_scale = np.divide(lengths[knee], thigh_length, out=np.ones_like(thigh_length),
                                where=thigh_length > 1e-8)
        shin_scale = np.divide(lengths[ankle], shin_length, out=np.ones_like(shin_length),
                               where=shin_length > 1e-8)
        thigh_shift = (thigh_scale - 1) * thigh
        foot_shift = thigh_shift + (shin_scale - 1) * shin
        points[..., knee, :] += thigh_shift
        points[..., ankle, :] += foot_shift
        points[..., toe, :] += foot_shift
    points[..., 1] += (foot_height - points[..., toes, 1].min(axis=-1))[..., None]


def normalize_training_legs(motion, offsets):
    # Recover the preceding pose so the first frame keeps its incoming interval.
    positions = motion[:, :66].reshape(-1, 22, 3).astype(np.float64)
    preceding = positions[:1] - motion[:1, 66:132].reshape(1, 22, 3)
    positions = np.concatenate((preceding, positions))
    _match_leg_lengths(positions, offsets)
    positions[..., 1] += np.maximum(0., -positions[..., 1].min(axis=-1))[:, None]
    rotations = rotation_6d_rows_to_matrix(motion[:, 132:264].reshape(-1, 22, 6))
    rotations = np.concatenate((rotations[:1], rotations))
    normalized = encode_global268(positions.astype(np.float32), rotations)[1:]
    result = motion.copy()
    result[:, :132] = normalized[:, :132]
    result[:, 264:] = normalized[:, 264:]
    if not motion[0, 66:132].any():
        result[0, 264:] = motion[0, 264:]
    return result


def plant_forecast(draft, history):
    """Use decoded toe contacts while executing a training rollout."""
    poses = draft[..., :66].reshape(*draft.shape[:2], 22, 3)
    toes = np.asarray(CONTACT_JOINTS)[[1, 3]]
    clearance = CONTACT_HEIGHTS.max()
    scores = np.clip(2 * (draft[..., [265, 267]] - .5), 0., 1.)
    heights = poses[:, :, toes, 1]
    near_ground = heights <= clearance
    drop = (scores * np.where(near_ground, heights, 0.)).max(-1)
    poses[..., 1] -= np.minimum(drop, poses[..., 1].min(-1))[..., None]

    previous = history[:, -1, :66].reshape(-1, 22, 3)
    shift = np.zeros((len(draft), 2), dtype=draft.dtype)
    for frame in range(draft.shape[1]):
        pose = poses[:, frame]
        pose[..., [0, 2]] += shift[:, None, :]
        offset = previous[:, toes][..., [0, 2]] - pose[:, toes][..., [0, 2]]
        planted = near_ground[:, frame] & (previous[:, toes, 1] <= clearance)
        reliable = np.linalg.norm(offset, axis=-1) <= .001 ** .5
        weight = scores[:, frame] * planted * reliable
        correction = (weight[..., None] * offset).sum(1) / np.maximum(1., weight.sum(1, keepdims=True))
        pose[..., [0, 2]] += correction[:, None, :]
        shift += correction
        previous = pose

    positions = draft[..., :66]
    draft[:, 0, 66:132] = positions[:, 0] - history[:, -1, :66]
    draft[:, 1:, 66:132] = np.diff(positions, axis=1)
    return draft


def decode_future(codec, before, forecast, counts, future, frames, slots):
    horizon = (frames < 3 * (counts[:, None] + future[:, None]))
    gather = (slots - counts[:, None]).clamp(0, FUTURE - 1)[..., None].expand(-1, -1, 64)
    latent = torch.where(
        (slots < counts[:, None])[..., None],
        before.gather(1, slots.clamp_max(FUTURE - 1)[..., None].expand(len(before), -1, 64)),
        forecast.gather(1, gather),
    )
    raw = codec.decode(latent, horizon).raw
    suffix = (counts[:, None] * 3 + frames[:, :60]).clamp_max(FRAMES - 1)
    return raw.gather(1, suffix[..., None].expand(-1, -1, raw.shape[-1]))


@torch.no_grad()
def advance_forecast(network, schedule, current, levels, history, words, history_level,
                     history_valid, future_valid, counts, timing, guidance):
    def repeat(value):
        return torch.cat((value, value))

    controls = empty_command(2 * len(current), current.device)
    context = {"timing": repeat(timing)}
    condition = (repeat(history), words, repeat(history_level), repeat(history_valid),
                 repeat(future_valid), repeat(counts), controls, context)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=current.is_cuda):
        for now, following in zip(levels[:-1], levels[1:], strict=True):
            timestep = now[None].expand(len(current), -1)
            cond, uncond = network(repeat(current), repeat(timestep), *condition).chunk(2)
            estimate = uncond + guidance * (cond - uncond)
            moved = schedule.ddim_step(current, estimate, now[None], following[None])
            current = torch.where((now != following)[None, :, None], moved, current)
            current = current.masked_fill(~future_valid[..., None], 0)
    return current


@torch.no_grad()
def rollout_with_plan_teacher(network, codec, schedule, batch, selected, empty, sampling, depth):
    """Roll out one token at a time and align the first coherent plan to the new boundary."""
    device = batch["raw"].device
    reference = batch["raw"][selected].cpu().numpy()
    count = batch["count"][selected]
    initial_frames = (3 * (count - depth)).tolist()
    executed = [row[:length].copy() for row, length in zip(reference, initial_frames, strict=True)]
    retained = [row[:0] for row in executed]
    previous_elapsed = batch["prior_elapsed"][selected] - .1 * (depth - 1)
    previous_duration = batch["prior_duration"][selected]
    frames = torch.arange(FRAMES, device=device)[None]
    slots = torch.arange(HISTORY + FUTURE, device=device)[None]
    all_future = torch.ones(len(executed), FUTURE, dtype=torch.bool, device=device)
    words = torch.cat((batch["prior_text"][selected], empty.expand(len(selected), -1)))
    for step in range(depth):
        counts = count - depth + step
        has_forecast = FUTURE - 1 if step else 0
        sizes = 3 * (counts + has_forecast)
        placements = [WindowPlacement.from_pose(history[-1], extrapolate=True) for history in executed]
        local = []
        for history, forecast, placement in zip(executed, retained, placements, strict=True):
            joined = np.concatenate((history, forecast))
            if len(forecast):
                first = len(history)
                joined[first, 66:132] = joined[first, :66] - history[-1, :66]
            local.append(pad_motion(placement.local(joined)))
        raw = torch.from_numpy(np.stack(local)).to(device)
        before, forecast, valid, forecast_valid, _ = latent_parts(
            codec, raw, frames < sizes[:, None], counts, sizes, sample=False
        )
        history_level = torch.full_like(valid, sampling["history_noise"], dtype=torch.long)
        history_level.scatter_(1, (counts - 1)[:, None], -1)
        history = schedule.corrupt(before, torch.randn_like(before), history_level).masked_fill(~valid[..., None], 0)
        levels = sampling_levels(sampling, has_forecast, device)
        noise = torch.randn_like(forecast)
        initialized = schedule.corrupt(forecast, noise, levels[0])
        current = torch.where(forecast_valid[..., None], initialized, noise)
        features = instruction_timing(previous_elapsed + .1 * step, previous_duration)
        current = advance_forecast(
            network, schedule, current, levels, history, words, history_level, valid, all_future, counts,
            features, sampling["text_guidance"],
        )
        decoded = decode_future(codec, before, current, counts, torch.full_like(counts, FUTURE), frames, slots)
        anchor = raw[torch.arange(len(raw), device=device), 3 * counts - 1]
        decoded = fuse_position_velocity(decoded, anchor[:, None]).cpu().numpy()
        world = np.stack([place.world(clip) for place, clip in zip(placements, decoded, strict=True)])
        last = np.stack([history[-1:] for history in executed])
        world = plant_forecast(world, last)
        if step == 0:
            teacher = world
        executed = [np.concatenate((history, clip[:3])) for history, clip in zip(executed, world, strict=True)]
        retained = [retain_forecast(previous, clip, 3, sampling["retained_weight"])
                    for previous, clip in zip(retained, world, strict=True)]

    carried, hints = [], []
    for row, history, plan, first, start in zip(reference, executed, retained, teacher, initial_frames, strict=True):
        placement = WindowPlacement.from_pose(history[-1], extrapolate=True)
        carried.append(pad_motion(placement.local(np.concatenate((history, plan)))))
        teacher_window = np.concatenate((row[:start], first))
        teacher_pose = WindowPlacement.from_pose(teacher_window[len(history) - 1], extrapolate=True)
        # Encode each target with the history it actually follows.
        hints.append(pad_motion(teacher_pose.local(teacher_window)))
    carried, hints = (torch.from_numpy(np.stack(values)).to(device) for values in (carried, hints))
    carry_size = 3 * count + 3 * (FUTURE - 1)
    hint_size = 3 * count + 3 * (FUTURE - depth)
    before, carried, *_ = latent_parts(codec, carried, frames < carry_size[:, None], count, carry_size, sample=False)
    _, hints, *_ = latent_parts(codec, hints, frames < hint_size[:, None], count, hint_size, sample=False)
    return before, carried, hints[:, 0]


def closed_loop_loss(network, codec, schedule, batch, empty, settings, sampling, update):
    raw, count, length = batch["raw"], batch["count"], batch["length"]
    device = raw.device
    hml = batch["hml"]
    depth = settings["rollout_depth"]
    selected = ((count > depth) & (batch["prior_elapsed"] + 1e-6 >= .1 * (depth - 1)) & ~hml
                & (torch.rand(len(raw), device=device) < settings["rollout_fraction"])).nonzero().flatten()
    actual_before, hints = None, None
    if len(selected):
        network.eval()
        try:
            actual_before, draft, hints = rollout_with_plan_teacher(
                network, codec, schedule, batch, selected, empty, sampling, depth
            )
        finally:
            network.train()
    valid = torch.arange(FRAMES, device=device)[None] < length[:, None]
    with torch.no_grad():
        posterior = codec.encode(raw, valid, sample_posterior=True)
        latents = posterior.sample
        latents[selected] = posterior.mean[selected]
        token = torch.arange(FUTURE, device=device)[None]
        history_keep = token < count[:, None]
        fraction = ((length[:, None] - 3 * (count[:, None] + token)).clamp(0, 3) / 3).float()
        keep = fraction > 0
        index = (count[:, None] + token).clamp_max(latents.shape[1] - 1)
        before = latents[:, :FUTURE].masked_fill(~history_keep[..., None], 0)
        future = latents.gather(1, index[..., None].expand(-1, -1, 64)).masked_fill(~keep[..., None], 0)
        if actual_before is not None:
            before[selected] = actual_before
    command = empty_command(len(raw), device)
    control_fraction = torch.where(hml, 1., settings["control_fraction"])
    controlled = torch.rand(len(raw), device=device) < control_fraction
    controlled[selected] = False
    ids = controlled.nonzero().flatten()
    if len(ids):
        index = (3 * count[ids, None] + torch.arange(60, device=device)[None]).clamp_max(FRAMES - 1)
        suffix = raw[ids].gather(1, index[..., None].expand(-1, -1, raw.shape[-1]))
        supplied = sample_control(suffix, length[ids] - 3 * count[ids], "mixed", update)
        supplied = normalize_command(supplied, codec.normalizer)
        for dest, source in zip(command, supplied, strict=True):
            dest[ids] = source
    history_level = torch.full_like(history_keep, sampling["history_noise"], dtype=torch.long)
    history_level.scatter_(1, (count - 1).clamp_min(0)[:, None], -1)
    random_levels = torch.randint(1000, history_keep.shape, device=device)
    random_levels[torch.rand(len(raw), device=device) < .5] = -1
    history_level[hml] = random_levels[hml]
    history = schedule.corrupt(before, torch.randn_like(before), history_level).masked_fill(~history_keep[..., None], 0)
    levels = torch.randint(1000, keep.shape, device=device)
    initial = future.clone()
    if len(selected):
        # Only carried positions came from a separate, earlier denoiser call.
        initial[selected, :FUTURE - 1] = draft[:, :FUTURE - 1]
        grid = sampling_levels(sampling, FUTURE - 1, device)
        levels[selected] = grid[0]
    noise = torch.randn_like(future)
    noisy = schedule.corrupt(initial, noise, levels)
    timing = instruction_timing(batch["elapsed"], batch["duration"])
    if actual_before is not None:
        noisy[selected, -1] = noise[selected, -1]
        # Supervise states on the training rollout's text-conditioned DDIM trajectory.
        round_index = update % (len(grid) - 1)
        if round_index:
            guidance_words = torch.cat((batch["text"][selected], empty.expand(len(selected), -1)))
            network.eval()
            try:
                noisy[selected] = advance_forecast(
                    network, schedule, noisy[selected], grid[:round_index + 1], history[selected],
                    guidance_words, history_level[selected], history_keep[selected], keep[selected],
                    count[selected], timing[selected], sampling["text_guidance"],
                )
            finally:
                network.train()
            levels[selected] = grid[round_index]
    noisy = noisy.masked_fill(~keep[..., None], 0)
    a, s = schedule.coefficients(levels)
    target = ((noisy - a * future) / s).masked_fill(~keep[..., None], 0)
    dropped = torch.rand(len(raw), 1, device=device) < .1
    words = torch.where(dropped, empty, batch["text"])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=noisy.is_cuda):
        predicted = network(noisy, levels, history, words, history_level, history_keep, keep, count, command,
                            {"timing": timing})
    snr = schedule.alpha_bar[levels] / (1 - schedule.alpha_bar[levels])
    errors = (predicted - target).square().mean(-1)
    if hints is not None:
        same_text = (batch["text"][selected] == batch["prior_text"][selected]).all(-1)
        teacher = (noisy[selected, 0] - a[selected, 0] * hints) / s[selected, 0]
        closure = (predicted[selected, 0] - teacher).square().mean(-1)
        errors[selected, 0] += settings["plan_consistency"] * closure * same_text * (~dropped[selected, 0])
    errors = errors * (settings["snr_cap"] / snr).clamp_max(1)
    return (errors * fraction).sum(), fraction.sum()


class ClosedLoopBatches:
    """Pair each timed training example with a motion-replay example."""

    def __init__(self, records, dataset, settings, seed):
        replay_dataset = settings["replay_dataset"]
        self.primary = [record for record in records if record.data["dataset"] == dataset]
        self.replay = [record for record in records if record.data["dataset"] == replay_dataset
                       and record.bounds[1] - record.bounds[0] >= FPS + 1]
        if not self.primary or not self.replay:
            raise ValueError("Closed-loop adaptation needs timed action windows and eligible replay windows.")
        if settings["batch_size"] < 2 or settings["batch_size"] % 2:
            raise ValueError("Closed-loop adaptation uses equal timed and replay batch sizes.")
        permutation = torch.Generator().manual_seed(seed)
        self.loader = DataLoader(
            range(len(self.primary)), batch_size=settings["batch_size"] // 2,
            shuffle=True, generator=permutation,
        )
        self.batches = len(self.loader)
        self.cold_fraction = settings["cold_fraction"]
        asset = ROOT / "assets" / "geometry" / (settings["leg_reference"] + ".npy")
        self.leg_offsets = np.load(asset, allow_pickle=False)
        self.seed = seed
        self.iterator = iter(())
        self.epoch = -1

    def sample(self):
        indices = next(self.iterator, None)
        if indices is None:
            self.iterator = iter(self.loader)
            self.epoch += 1
            indices = next(self.iterator)
        rows = []
        for index in indices.tolist():
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            rows.append(timed_window(self.primary[index], rng, self.cold_fraction, self.leg_offsets))
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index, 11]))
            rows.append(replay_window(self.replay[int(rng.integers(len(self.replay)))], rng))
        return rows


def window_data(record, boundary, count, future, text, previous, elapsed, duration,
                previous_elapsed, previous_duration, leg_offsets=None, *, replay=False):
    prefix = TOKEN_FRAMES * count
    world = record.motion[boundary - prefix:boundary + future]
    if leg_offsets is not None:
        world = normalize_training_legs(world, leg_offsets)
    anchor = world[prefix - 1] if prefix else world[0]
    local = WindowPlacement.from_pose(anchor, extrapolate=bool(prefix)).local(world)
    return dict(raw=pad_motion(local), length=len(world), count=count,
                text=text, previous_text=previous, elapsed=np.float32(elapsed), duration=np.float32(duration),
                prior_elapsed=np.float32(previous_elapsed), prior_duration=np.float32(previous_duration), hml=replay)


def timed_window(record, rng, cold_fraction, leg_offsets):
    instructions = record.instructions()
    current = instructions[-1]
    start, stop = current["start"], current["end"]
    duration = instruction_duration(current)
    history_start = int(record.data.get("history_start", 0))
    if len(instructions) == 1:
        if stop - start < 6:
            raise ValueError("An ordinary training interval needs at least six frames.")
        boundary = int(rng.integers(start + TOKEN_FRAMES, stop - TOKEN_FRAMES + 1))
        elapsed = (boundary - start) / FPS
        previous = current["text"]
        previous_duration = duration
        previous_elapsed = max(0., elapsed - TOKEN_FRAMES / FPS)
    elif len(instructions) == 2:
        earlier = instructions[0]
        history_start = int(earlier["start"])
        boundary, elapsed = start, 0.
        previous = earlier["text"]
        onset = int(earlier.get("clock_start", earlier["start"]))
        previous_duration = max(TOKEN_FRAMES / FPS, (boundary - onset) / FPS)
        previous_elapsed = previous_duration - TOKEN_FRAMES / FPS
        if (stop - boundary) % TOKEN_FRAMES:
            raise ValueError("A transition training window ends on its native token boundary.")
    else:
        raise ValueError("Each timed training record contains one action or a pair of adjacent actions.")
    count = min(HISTORY, (boundary - history_start) // TOKEN_FRAMES)
    if rng.random() < cold_fraction:
        count = 0
    future = min(TOKEN_FRAMES * FUTURE, stop - boundary)
    return window_data(record, boundary, count, future, current["text"], previous, elapsed, duration,
                       previous_elapsed, previous_duration, leg_offsets)


def replay_window(record, rng):
    start, stop = record.bounds
    boundary = int(rng.integers(start, stop - TOKEN_FRAMES + 1))
    available = min(HISTORY, (boundary - record.data.get("history_start", 0)) // TOKEN_FRAMES)
    count = int(rng.integers(available + 1))
    future = min(TOKEN_FRAMES * FUTURE, stop - boundary) // TOKEN_FRAMES * TOKEN_FRAMES
    phrase = str(rng.choice(record.captions))
    elapsed, duration = (boundary - start) / FPS, (stop - start) / FPS
    return window_data(record, boundary, count, future, phrase, phrase, elapsed, duration,
                       max(0., elapsed - TOKEN_FRAMES / FPS), duration, replay=True)
