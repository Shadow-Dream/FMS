"""Window sampling and training for A³VAE, Controllable DFoT, and task adaptation."""
import math
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fms.a3vae.reconstruction_loss import a3vae_loss
from fms.adaptation.lora import install_lora, tensor_state
from fms.adaptation.reactor_objective import motion_geometry, reaction_retention
from fms.adaptation.scene.observations import rest_geometry, scene_context
from fms.adaptation.scene.samp_pose import (
    PosePredictor,
    history_features,
    scene_dimensions,
)
from fms.checkpoints import (
    make_codec,
    make_denoiser,
    read_tensors,
    save_weights,
    weights_path,
)
from fms.config import (
    FPS,
    FUTURE_FRAMES,
    FUTURE_TOKENS,
    LATENT_DIM,
    WINDOW_FRAMES,
)
from fms.dfot.denoiser import instruction_timing
from fms.dfot.spatial_controls import empty_command, normalize_command, sample_control
from fms.dfot.token_diffusion import TokenwiseDDIM, sampling_levels
from fms.manifests import instruction_duration, read_manifest
from fms.motion.rotations import heading_from_sixd, rotation_6d_to_matrix
from fms.motion.skeleton import forward_kinematics
from fms.motion.window_geometry import WindowPlacement, fuse_position_velocity
from fms.text_encoders import SentenceT5TextEncoder

CODEC_PHASES = {"vae", "decoder", "encoder"}


def pad_motion(motion):
    output = np.zeros((WINDOW_FRAMES, motion.shape[-1]), dtype=np.float32)
    output[:len(motion)] = motion
    return output


def sample_window(record, condition, phase, settings, rng, *, pose_boundary=None):
    start, end = record.bounds
    reconstruct = phase in CODEC_PHASES
    text = "" if reconstruct or not record.captions else str(rng.choice(record.captions))
    timeline = record.instructions() if not reconstruct and phase != "pose" and "instructions" in record.data else []
    instruction_end = end
    if timeline:
        active = int(rng.integers(len(timeline)))
        instruction = timeline[active]
        start, instruction_end, text = instruction["start"], instruction["end"], instruction["text"]
        end = (timeline[active + 1]["end"] if phase == "replay" and active + 1 < len(timeline)
               else instruction_end)
    source = record.motion
    role = int(rng.integers(2)) if source.ndim == 3 else -1
    person = source if role == -1 else source[:, role]
    if not reconstruct and role != -1:
        individual = record.individual_caption(role)
        probability = settings.get("individual_caption_probability", 1.0)
        # Draw the annotation type after fixing the reactor's role. A missing
        # description leaves the other type available for this same motion.
        if individual is not None and (not text or probability == 1 or rng.random() < probability):
            text = individual
    if reconstruct and not settings.get("articulated"):
        if phase == "vae":
            start, end = 0, len(source)
        length = min(WINDOW_FRAMES, end - start)
        first = int(rng.integers(start, end - length + 1))
        count = 0
        boundary = first
    else:
        # Sample the temporal boundary before choosing how many complete
        # history tokens fit without crossing the source history limit.
        general = record.data["dataset"] == "hml" and phase != "pose"
        minimum = 3 if general else 1
        if end > instruction_end:
            # Replay uninterrupted source transitions from training recordings.
            start = max(start, instruction_end - FUTURE_FRAMES + 1)
        boundary = int(rng.integers(start, min(instruction_end, end - minimum + 1))) if end > instruction_end else int(
            rng.integers(start, end - minimum + 1))
        history_start = int(record.data.get("history_start", 0))
        available = min(10, (boundary - history_start) // 3)
        count = int(rng.integers(0, available + 1))
        if phase == "pose":
            earliest = max(start, history_start + FPS)
            boundary = pose_boundary
            if boundary is None:
                boundary = earliest + 3 * int(rng.integers((end - earliest + 2) // 3))
            count = FPS // 3
        first = boundary - 3 * count
        future = min(FUTURE_FRAMES, end - boundary)
        future = future // 3 * 3 if general else future
        length = 3 * count + future
    world = person[first:first + length]
    if reconstruct:
        # The VAE's spatial anchor is independent of the prediction boundary.
        placement = WindowPlacement.from_pose(world[int(rng.integers(length))])
    else:
        placement = WindowPlacement.from_pose(world[3 * count - 1] if count else None, extrapolate=True)
    sample = dict(raw=pad_motion(placement.local(world)), length=length, count=count, text=text)
    if settings.get("articulated"):
        times = np.arange(first, first + WINDOW_FRAMES)
        peaks = np.asarray(record.data.get("peak_frames", []))
        near = np.isin(times, np.concatenate((peaks - 1, peaks, peaks + 1)))
        sample["peaks"] = near
    if reconstruct:
        return sample
    if condition == "timing":
        instruction_start = instruction["start"] if timeline else start
        duration = instruction_duration(instruction) if timeline else (instruction_end - instruction_start) / FPS
        sample.update(elapsed=(boundary - instruction_start) / FPS, duration=duration)
    if condition in ("scene", "joint_scene"):
        pelvis = world[3 * count - 1, :3] if count else placement.origin
        if phase == "pose":
            sample["size"] = np.asarray(scene_dimensions(record.scene), dtype=np.float32)
            sample["pose_captions"] = record.captions
        else:
            scene, goal = record.scene_at(max(0, boundary - 1))
            if record.data["dataset"] == "lingo":
                goal = world[-1, :3]
            axes = settings.get("goal_axes", (0, 1, 2))
            clock_origin = int(record.data.get("clock_start", start))
            sample["scene"] = scene_context(scene, placement, pelvis, goal, (boundary - clock_origin) / FPS, axes)
    if condition == "partner":
        actor = placement.local(source[first:first + length, 1 - role])
        sample["actor"] = pad_motion(actor)
    return sample


class WindowBatches:
    def __init__(self, records, config, phase, settings, rng):
        self.records = defaultdict(list)
        self.condition = config["condition"]
        self.rng, self.phase, self.settings = rng, phase, settings
        self.mix = settings.get("mix", {config["dataset"]: settings["batch_size"]})
        seen = set()
        for record in records:
            source = record.folder / record.data["motion"]
            dataset = record.data["dataset"]
            start, end = record.bounds
            if phase == "vae" and source in seen:
                continue
            if dataset == "hml" and phase not in CODEC_PHASES and end - start < 31:
                continue
            if phase == "pose" and (not record.captions or end <= max(start, record.data.get("history_start", 0) + FPS)):
                continue
            seen.add(source)
            self.records[dataset].append(record)
        self.settings = dict(settings, goal_axes=config.get("scene", {}).get("goal_axes", (0, 1, 2)))
        missing = self.mix.keys() - self.records.keys()
        if missing:
            raise ValueError(f"Training manifest needs eligible intervals from {', '.join(sorted(missing))}")
        self.batches = settings.get("batches", math.ceil(sum(len(self.records[name]) for name in self.mix) / settings["batch_size"]))

    def sample(self):
        rows = []
        for dataset, count in self.mix.items():
            records = self.records[dataset]
            ids = self.rng.integers(len(records), size=count)
            rows.extend(sample_window(records[index], self.condition, self.phase, self.settings, self.rng) for index in ids)
        return rows


def collate(rows, device):
    def stack(values):
        return torch.as_tensor(np.stack(values), device=device)
    data = {key: stack([row[key] for row in rows]) for key in rows[0] if key not in {"text", "previous_text", "scene", "pose_captions"}}
    data["words"] = [row["text"] for row in rows]
    if "previous_text" in rows[0]:
        data["previous_words"] = [row["previous_text"] for row in rows]
    if "pose_captions" in rows[0]:
        data["pose_captions"] = [row["pose_captions"] for row in rows]
    if "scene" in rows[0]:
        data["scene"] = {key: stack([row["scene"][key] for row in rows]) for key in rows[0]["scene"]}
    data["frames"] = torch.arange(WINDOW_FRAMES, device=device)[None] < data["length"][:, None]
    return data


def latent_parts(codec, raw, valid, count, length, *, sample):
    parts = torch.arange(FUTURE_TOKENS, device=raw.device)[None]
    posterior = codec.encode(raw, valid, sample_posterior=sample)
    encoded = posterior.sample if sample else posterior.mean
    history_valid = parts < count[:, None]
    fraction = ((length[:, None] - 3 * (count[:, None] + parts)).clamp(0, 3) / 3).float()
    future_valid = fraction > 0
    indices = (count[:, None] + parts).clamp_max(encoded.shape[1] - 1)
    future = encoded.gather(1, indices[..., None].expand(-1, -1, LATENT_DIM))
    return (encoded[:, :FUTURE_TOKENS].masked_fill(~history_valid[..., None], 0),
            future.masked_fill(~future_valid[..., None], 0), history_valid, future_valid, fraction)


@torch.no_grad()
def replace_history(network, codec, schedule, batch, texts, config):
    """Detached closed-loop reactor histories share the online observation cutoff."""
    raw, actor, count = batch["raw"], batch["actor"], batch["count"]
    chosen = (count > 0) & (torch.rand(len(raw), device=raw.device) < config["training"]["generator"]["generated_history_fraction"])
    ids = chosen.nonzero().flatten()
    if not len(ids):
        return
    raw_window, actor_window = raw[ids].clone(), actor[ids].clone()
    target_count = count[ids]
    boundary = (target_count - 3).clamp_min(0)
    frames = torch.arange(WINDOW_FRAMES, device=raw.device)[None]
    for index, end in enumerate(boundary.tolist()):
        observed = raw_window[index, :3 * end]
        placement = WindowPlacement.from_pose(observed[-1].cpu().numpy() if end else None, extrapolate=True)
        valid = int(batch["length"][ids[index]])
        raw_window[index, :valid] = torch.as_tensor(placement.local(raw_window[index, :valid].cpu().numpy()), device=raw.device)
        actor_window[index, :valid] = torch.as_tensor(placement.local(actor_window[index, :valid].cpu().numpy()), device=raw.device)
    past_valid = frames < 3 * boundary[:, None]
    parts = torch.arange(FUTURE_TOKENS, device=raw.device)[None]
    history_valid = parts < boundary[:, None]
    future_valid = parts < (target_count - boundary)[:, None]
    history = raw.new_zeros(len(ids), FUTURE_TOKENS, LATENT_DIM)
    has_past = boundary > 0
    if has_past.any():
        history[has_past] = codec.encode(raw_window[has_past], past_valid[has_past],
                                         sample_posterior=False).mean[:, :FUTURE_TOKENS]
    history = history.masked_fill(~history_valid[..., None], 0)
    settings = config["sampling"]
    hlevels = torch.full(history_valid.shape, settings["history_noise"], device=raw.device, dtype=torch.long)
    noised = schedule.corrupt(history, torch.randn_like(history), hlevels).masked_fill(~history_valid[..., None], 0)
    future = torch.randn_like(history).masked_fill(~future_valid[..., None], 0)
    context = {"actor": actor_window, "actor_valid": past_valid}
    table = sampling_levels(settings, 0, raw.device)
    was_training = network.training
    network.eval()
    try:
        for level, following in zip(table[:-1], table[1:]):
            lev = level[None].expand(len(ids), -1)
            prediction = network(future, lev, noised, texts[ids], hlevels, history_valid, future_valid,
                                 boundary, empty_command(len(ids), raw.device), context)
            future = schedule.ddim_step(future, prediction, lev, following[None])
            future = future.masked_fill(~future_valid[..., None], 0)
    finally:
        network.train(was_training)
    tokens = torch.arange(30, device=raw.device)[None]
    prior = history.gather(1, tokens.clamp_max(19)[..., None].expand(len(ids), -1, LATENT_DIM))
    generated = future.gather(1, (tokens - boundary[:, None]).clamp(0, 19)[..., None].expand(-1, -1, LATENT_DIM))
    latent = torch.where((tokens < boundary[:, None])[..., None], prior, generated)
    decoded = codec.decode(latent, frames < 3 * target_count[:, None]).raw
    for index, row in enumerate(ids.tolist()):
        begin, end = 3 * int(boundary[index]), 3 * int(target_count[index])
        length = int(batch["length"][row])
        raw_window[index:index + 1, begin:end] = fuse_position_velocity(decoded[index:index + 1, begin:end], raw_window[index:index + 1, :begin])
        placement = WindowPlacement.from_pose(raw_window[index, end - 1].cpu().numpy(), extrapolate=True)
        raw[row, :length] = torch.as_tensor(placement.local(raw_window[index, :length].cpu().numpy()), device=raw.device)
        actor[row, :length] = torch.as_tensor(placement.local(actor_window[index, :length].cpu().numpy()), device=raw.device)


def diffusion_loss(network, codec, schedule, batch, settings, config, text, update, *, reference=None):
    raw, count, valid = batch["raw"], batch["count"], batch["frames"]
    kind = config["condition"]
    dense = text(batch["words"])
    if kind == "partner":
        replace_history(network, codec, schedule, batch, dense, config)
    with torch.no_grad():
        clean_history, future, history_valid, future_valid, fraction = latent_parts(
            codec, raw, valid, count, batch["length"], sample=True,
        )
    gathered = 3 * count[:, None] + torch.arange(FUTURE_FRAMES, device=raw.device)[None]
    suffix = raw.gather(1, gathered.clamp_max(WINDOW_FRAMES - 1)[..., None].expand(-1, -1, raw.shape[-1]))
    length = batch["length"] - 3 * count
    command = sample_control(suffix, length, settings.get("controls"),
                             5000 if kind == "joint_scene" else update,
                             axes=config.get("scene", {}).get("goal_axes", (0, 1, 2)),
                             active_probability=settings.get("control_probability"))
    command = normalize_command(command, codec.normalizer)
    # Sample levels independently per token. A random half of the batch
    # receives entirely clean history.
    hl = torch.randint(schedule.alpha_bar.numel(), history_valid.shape, device=raw.device)
    hl[torch.randperm(len(raw), device=raw.device)[:(len(raw) + 1) // 2]] = -1
    history = schedule.corrupt(clean_history, torch.randn_like(clean_history), hl).masked_fill(~history_valid[..., None], 0)
    levels = torch.randint(schedule.alpha_bar.numel(), future_valid.shape, device=raw.device)
    geometry = settings.get("motion_objective")
    if geometry is not None:
        # Geometry is estimated from coherent, sufficiently denoised motion.
        # Give selected sequences one shared level across their future tokens.
        count_uniform = int(len(raw) * geometry["uniform_t_fraction"])
        uniform = torch.randperm(len(raw), device=raw.device)[:count_uniform]
        levels[uniform] = torch.randint(schedule.alpha_bar.numel(), (count_uniform, 1), device=raw.device)
    epsilon = torch.randn_like(future)
    noisy = schedule.corrupt(future, epsilon, levels).masked_fill(~future_valid[..., None], 0)
    dropout = torch.rand(len(raw), device=raw.device) < 0.1
    dense = torch.where(dropout[:, None], text([""]), dense)
    context = None
    if kind == "timing":
        timing = instruction_timing(batch["elapsed"].float(), batch["duration"].float())
        if settings.get("previous_future_tokens"):
            from fms.dfot.timed_training import scheduled_conditioning

            dense, timing = scheduled_conditioning(batch, dense, text, dropout)
        context = {"timing": timing}
    if kind in ("scene", "joint_scene"):
        context = batch["scene"]
        context["present"] &= torch.rand(len(raw), device=raw.device) >= settings.get("scene_dropout", 0)
        context["goal_valid"] &= torch.rand(len(raw), device=raw.device) >= settings.get("goal_dropout", 0)
    if kind == "partner":
        actor_valid = torch.arange(WINDOW_FRAMES, device=raw.device)[None] < 3 * count[:, None]
        n_causal = int(len(raw) * settings.get("causal_actor_fraction", 0))
        causal = torch.randperm(len(raw), device=raw.device)[:n_causal]
        actor_valid[causal] = valid[causal]
        context = {"actor": batch["actor"], "actor_valid": actor_valid}
    with torch.autocast(raw.device.type, dtype=torch.bfloat16, enabled=settings.get("precision") == "bf16"):
        prediction = network(noisy, levels, history, dense, hl, history_valid, future_valid, count, command, context)
        if reference is not None:
            # Match the frozen reactor on the exact same noisy state and actor visibility.
            with torch.no_grad():
                expected = reference(noisy, levels, history, dense, hl, history_valid, future_valid, count, command, context)
    # L_diff = sum(chi * ||eps_hat - eps||²) / (latent_dim * sum(chi)).
    # Each chi is the fraction of real frames in its future token.
    error = (prediction.float() - epsilon).square().mean(-1)
    signal = schedule.alpha_bar[levels]
    if "snr_cap" in settings:
        # Min-SNR weights scale the token errors while preserving the valid-frame denominator.
        snr = signal / (1 - signal)
        error = error * (settings["snr_cap"] / snr).clamp_max(1)
    if "replay" in batch:
        # Give the timed and replay domains equal weight after normalizing
        # each domain by its own number of valid future frames.
        replay = batch["replay"].bool()
        return sum((error[subset] * fraction[subset]).sum() / fraction[subset].sum()
                   for subset in (replay, ~replay)) * 0.5
    loss = (error * fraction).sum() / fraction.sum()
    if geometry is not None:
        rows = uniform[signal[uniform, 0] >= geometry["min_alpha_bar"]]
        if len(rows):
            clean = schedule.clean(noisy[rows], prediction[rows], levels[rows])
            loss = loss + motion_geometry(codec, clean, clean_history[rows], raw[rows], batch["actor"][rows],
                                          valid[rows], count[rows], geometry["weights"])
    if reference is not None:
        loss = loss + settings["retention_weight"] * reaction_retention(
            prediction, expected, signal, fraction, command)
    return loss


def codec_loss(model, batch, geometry=None):
    raw, valid = batch["raw"], batch["frames"]
    output = model(raw, valid, sample_posterior=True)
    loss = a3vae_loss(model, output, raw)
    if geometry is None:
        return loss
    # Weight peak frames and their neighbors by three. Also average the
    # hardest quarter of valid future frames in the articulated-joint loss.
    rest, parents = geometry
    decoded = output.reconstruction.raw
    rotations = rotation_6d_to_matrix(decoded[..., 132:264].reshape(*raw.shape[:2], 22, 6))
    joints = forward_kinematics(decoded[..., :3], rotations, rest, parents)[0].flatten(-2)
    diff = (joints - raw[..., :66]) / model.normalizer.std[:66]
    errors = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none").mean(-1)
    use = valid & (torch.arange(WINDOW_FRAMES, device=raw.device)[None] >= 3 * batch["count"][:, None])
    peaks = batch["peaks"]
    if not peaks.any():
        with torch.no_grad():
            peak_idx = errors.detach().masked_fill(~use, -1.0).argmax(dim=1, keepdim=True)
            frames = torch.arange(WINDOW_FRAMES, device=raw.device)[None]
            peaks = use & ((frames - peak_idx).abs() <= 1)
    weights = use * torch.where(peaks, 3, 1)
    mean = (errors * weights).sum(1) / weights.sum(1)
    hardest = torch.stack([row[keep].topk(max(1, int(keep.sum()) // 4)).values.mean() for row, keep in zip(errors, use)])
    return loss + 0.25 * (0.5 * (mean + hardest)).mean()


def pose_geometry(batch):
    raw, count = batch["raw"], batch["count"]
    past = torch.cat([history_features(row[None, :3 * int(n)]) for row, n in zip(raw, count)])
    length = batch["length"] - 3 * count
    ticks = torch.arange(20, device=raw.device)[None] * 3
    query = torch.cat((ticks.expand(len(raw), -1), length[:, None] - 1), 1)
    indices = (query + 3 * count[:, None]).clamp_max(WINDOW_FRAMES - 1)
    frames = raw.gather(1, indices[..., None].expand(-1, -1, raw.shape[-1]))
    xyz = frames[..., :66].reshape(len(raw), 21, 22, 3)
    relative = (xyz - xyz[:, :, :1]).flatten(-2)
    valid = query < length[:, None]
    return past, xyz[:, :20, 0], batch["size"], length, relative, frames[..., 132:138], valid


def pose_inputs(batch, text):
    past, root, dimensions, length, relative, rotation, valid = pose_geometry(batch)
    heading = rotation.new_zeros(len(root), 21, 2)
    heading[valid] = heading_from_sixd(rotation[valid])
    captions = batch["pose_captions"]
    tokens = text([caption for references in captions for caption in references])
    unit = F.normalize(tokens, dim=-1, eps=1e-8)
    words = torch.stack([group.mean(0) for group in unit.split([len(references) for references in captions])])
    return past, root, words, dimensions, length, relative, heading, valid


def pose_loss(model, values):
    *features, target, heading, valid = values
    position, direction = model(*features)
    target = (target - model.pose_mean) / model.pose_std
    squared = (position[..., 3:] - target[..., 3:]).square().mean(-1)
    velocity = position[:, 1:20, 3:] - position[:, :19, 3:] - target[:, 1:20, 3:] + target[:, :19, 3:]
    adjacent = valid[:, 1:20] & valid[:, :19]
    angular = (direction - heading).square().mean(-1)
    return ((squared + 0.1 * angular) * valid).sum() / valid.sum() + 0.1 * (
        velocity.square().mean(-1) * adjacent).sum() / adjacent.sum().clamp_min(1)


def learning_rate(update, budget, warmup, floor):
    if update < warmup:
        return (update + 1) / warmup
    progress = (update - warmup) / max(1, budget - warmup)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def parameter_groups(network, settings, *, transfer=False):
    main, auxiliary = [], []
    for name, param in network.named_parameters():
        if param.requires_grad:
            group = auxiliary if name.startswith("prompt_progress.") or (transfer and not name.startswith("base.")) else main
            group.append(param)
    rate = settings["learning_rate"]
    return [dict(params=params, lr=lr) for params, lr in
            ((main, rate), (auxiliary, settings.get("auxiliary_rate", rate))) if params]


def train_epochs(model, batches, loss, settings, *, epochs, groups, after_epoch=None):
    # Each phase uses its configured update budget, linear warm-up,
    # and cosine decay to the configured minimum rate.
    optimizer = torch.optim.AdamW(
        groups, weight_decay=settings.get("weight_decay", 0.0),
        fused=True if settings.get("fused_adam") and next(model.parameters()).is_cuda else None,
    )
    budget = settings.get("schedule_epochs", epochs) * batches.batches
    decay = settings.get("ema_decay")
    average = ({name: param.detach().clone() for name, param in model.named_parameters()}
               if decay and "ema_start" not in settings else None)
    ema_start = settings.get("ema_start", 0)
    rates = [group["lr"] for group in optimizer.param_groups]
    model.train()
    update = 0
    for epoch in range(epochs):
        for _ in range(batches.batches):
            factor = learning_rate(update, budget, settings["warmup"], settings.get("minimum_rate", 0.0))
            for group, rate in zip(optimizer.param_groups, rates):
                group["lr"] = factor * rate
            optimizer.zero_grad(set_to_none=True)
            objective = loss(batches.sample(), update)
            if not torch.isfinite(objective):
                raise FloatingPointError("Training objective became nonfinite")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if decay and update + 1 >= ema_start:
                with torch.no_grad():
                    if average is None:
                        average = {name: param.detach().clone() for name, param in model.named_parameters()}
                    else:
                        torch._foreach_lerp_(list(average.values()), list(model.parameters()), 1 - decay)
            update += 1
        if after_epoch is not None:
            after_epoch(epoch + 1)
    return average


def pose_normalization(fitting, dataset, device):
    """Population statistics over all windows of the fitting partition."""
    def windows():
        for record in fitting.records[dataset]:
            start, end = record.bounds
            first = max(start, int(record.data.get("history_start", 0)) + FPS)
            for boundary in range(first, end, 3):
                yield sample_window(record, fitting.condition, fitting.phase, fitting.settings,
                                    fitting.rng, pose_boundary=boundary)

    moments = {}
    stream = windows()
    while rows := list(islice(stream, fitting.settings["batch_size"])):
        past, root, scene, _, poses, _, valid = pose_geometry(collate(rows, device))
        root_valid = valid[:, :root.shape[1], None]
        for label, value, mask in (("feature", past, None), ("root", root, root_valid),
                                   ("scene", scene, None), ("pose", poses[valid], None)):
            value = value.double()
            weight = torch.ones_like(value[..., :1]) if mask is None else mask
            total = weight.sum(0)
            first = (value * weight).sum(0)
            second = (value.square() * weight).sum(0)
            if label in moments:
                previous = moments[label]
                total, first, second = (new + old for new, old in zip((total, first, second), previous))
            moments[label] = total, first, second

    floor = {"feature": [0.02] * 66 + [0.002] * 66, "root": 0.02, "scene": 0.05, "pose": 0.05}
    statistics = {}
    for label, (count, first, second) in moments.items():
        mean = first / count.clamp_min(1)
        scale = (second / count.clamp_min(1) - mean.square()).clamp_min(0).sqrt()
        minimum = torch.as_tensor(floor[label], dtype=scale.dtype, device=scale.device)
        statistics[label + "_mean"] = mean.float()
        statistics[label + "_std"] = scale.maximum(minimum).float()
    return statistics


def train_pose(config, phase, settings, records, text, device, rng, destination):
    source = sorted({str(record.folder / record.data["motion"]) for record in records if record.data["dataset"] == config["dataset"]})
    if len(source) < 2:
        raise ValueError("Pose training needs separate fitting and validation source motions")
    held = set(rng.choice(source, size=max(1, math.ceil(len(source) * 0.125)), replace=False))
    fitting = [record for record in records if str(record.folder / record.data["motion"]) not in held]
    heldout = [record for record in records if str(record.folder / record.data["motion"]) in held]
    train_set = WindowBatches(fitting, config, phase, settings, rng)
    valid_set = WindowBatches(heldout, config, phase, settings, rng)
    statistics = pose_normalization(train_set, config["dataset"], device)
    model = PosePredictor(statistics).to(device)
    validation = pose_inputs(collate(valid_set.sample(), device), text)

    def save_selected(epoch):
        if epoch == settings["selection_epoch"]:
            model.eval()
            with torch.no_grad():
                if not torch.isfinite(pose_loss(model, validation)):
                    raise FloatingPointError("Pose validation objective became nonfinite")
            save_weights(destination, tensor_state(model))
            model.train()

    train_epochs(model, train_set,
                 lambda rows, _: pose_loss(model, pose_inputs(collate(rows, device), text)), settings,
                 epochs=settings["epochs"], groups=parameter_groups(model, settings), after_epoch=save_selected)


def align_text_projection(records, text, weights, settings, device, seed):
    pairs = sorted({(pair["description"], pair["action_label"].strip())
                    for record in records for pair in record.data.get("caption_pairs", [])
                    if pair["description"] and pair["action_label"].strip()})
    if not pairs:
        raise ValueError("Text alignment requires paired descriptions and source action labels in the training split.")
    descriptions, labels = zip(*pairs)
    empty = text([""])[0]
    source = text(list(descriptions))
    target = torch.lerp(source, text(list(labels)), settings["label_weight"]) - empty
    source = source - empty

    # Fit the centered map in frozen Sentence-T5 space, then compose it with
    # the denoiser's text projection. The empty CFG condition is preserved.
    matrix = torch.nn.Parameter(torch.eye(source.shape[1], device=device))
    average = matrix.detach().clone()
    optimizer = torch.optim.AdamW([matrix], lr=settings["learning_rate"],
                                  weight_decay=0., fused=device.type == "cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    batch_size = settings["batch_size"]
    budget = math.ceil(len(pairs) / batch_size) * settings["schedule_epochs"]
    update = 0
    for _ in range(settings["epochs"]):
        permutation = torch.randperm(len(pairs), device=device, generator=generator)
        for batch in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = (F.linear(source[batch], matrix) - target[batch]).square().mean()
            loss.backward()
            rate = learning_rate(update, budget, settings["warmup"], 0.)
            optimizer.param_groups[0]["lr"] = settings["learning_rate"] * rate
            optimizer.step()
            average.lerp_(matrix.detach(), 1. - settings["ema_decay"])
            update += 1
    if not torch.isfinite(average).all():
        raise FloatingPointError("The fitted text alignment must be finite.")

    state = read_tensors(weights)
    weight = state["emb_proj.1.weight"]
    bias = state["emb_proj.1.bias"]
    reference = empty.double().cpu()
    folded = weight.double() @ average.double().cpu()
    state["emb_proj.1.weight"] = folded.to(weight.dtype)
    state["emb_proj.1.bias"] = (bias.double() + weight.double() @ reference - folded @ reference).to(bias.dtype)
    return state


def train(config, manifest, output, device, *, phase="all", initialize=None, codec_path=None,
          statistics_path=None, spatial_epochs=None, seed=1234, reference_weights=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(device)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    records = read_manifest(manifest, split="train", default_dataset=config["dataset"])
    entries = config["training"]
    if phase != "all" and phase not in entries:
        raise ValueError(f"Unknown training phase {phase}")
    order = config.get("training_order", entries) if phase == "all" else (phase,)
    selected = {name: entries[name] for name in order}
    if reference_weights is not None and (config["condition"] != "partner" or "generator" not in selected):
        raise ValueError("Reference weights apply to actor–reactor generator training.")
    chosen = {name: dict(settings) for name, settings in selected.items()}
    for settings in chosen.values():
        if settings.get("spatial_epochs", 0) is None:
            if spatial_epochs is None or not 0 < spatial_epochs < settings["epochs"]:
                raise ValueError("Set the spatial-attention phase length within the configured scene training budget")
            settings["spatial_epochs"] = spatial_epochs
    kind = config["condition"]
    text = None
    for stage, settings in chosen.items():
        stage_records = [record for record in records if stage in record.data.get("training_stages", (stage,))]
        upstream = initialize
        if upstream is None and stage == "generator" and reference_weights is not None:
            upstream = reference_weights
        predecessor = settings.get("initialize")
        if upstream is None and predecessor:
            upstream = (weights_path(predecessor) if predecessor == "interx" else destination / (predecessor + ".safetensors"))
        target = destination / (stage + ".safetensors")
        if stage == "pose":
            text = text or SentenceT5TextEncoder(device)
            train_pose(config, stage, settings, stage_records, text, device, rng, target)
            continue
        if stage == "text_alignment":
            if upstream is None:
                raise ValueError("Text alignment requires the trained denoiser weights.")
            text = text or SentenceT5TextEncoder(device)
            paired = [record for record in stage_records if record.data["dataset"] == config["dataset"]]
            save_weights(target, align_text_projection(paired, text, upstream, settings, device, seed))
            initialize = None
            continue
        if stage == "closed_loop":
            from fms.dfot.closed_loop_training import ClosedLoopBatches, closed_loop_loss

            if kind != "timing" or upstream is None or not upstream.is_file():
                raise ValueError("The timed closed-loop phase requires its adapted initialization weights.")
            text = text or SentenceT5TextEncoder(device)
            batches = ClosedLoopBatches(stage_records, config["dataset"], settings, seed)
            codec = make_codec(config, device, path=codec_path).eval().requires_grad_(False)
            model = make_denoiser(config, codec.normalizer, device, path=upstream)
            schedule = TokenwiseDDIM().to(device)
            sampling = settings["sampling"]
            empty = text([""])

            def loss(rows, update):
                batch = collate(rows, device)
                batch["text"] = text(batch["words"])
                batch["prior_text"] = text(batch["previous_words"])
                total, valid = closed_loop_loss(model, codec, schedule, batch, empty, settings, sampling, update)
                return total / valid

            average = train_epochs(model, batches, loss, settings, epochs=settings["epochs"],
                                   groups=parameter_groups(model, settings))
            if settings.get("restore_conditioning"):
                # Preserve the replay denoiser's text, timing, and cross-attention conditioning.
                for name, parameter in read_tensors(upstream).items():
                    projection = name.startswith(("emb_proj.", "prompt_progress."))
                    attention = name.startswith("decoder.") and ".multihead_attn." in name
                    if projection or attention:
                        average[name] = parameter
            save_weights(target, {name: value.detach().cpu() for name, value in average.items()})
            initialize = None
            continue
        if "window_modes" in settings:
            from fms.dfot.timed_training import TimedReplayBatches

            batches = TimedReplayBatches(stage_records, config, settings, rng)
        else:
            batches = WindowBatches(stage_records, config, stage, settings, rng)
        if stage in CODEC_PHASES:
            if stage == "vae":
                statistics = None
                if statistics_path:
                    stats = read_tensors(statistics_path)
                    statistics = stats["mean"], stats["std"]
                model = make_codec(config, device, path=upstream, initialize=upstream is not None, statistics=statistics)
            else:
                path = upstream or (destination / "decoder.safetensors" if stage == "encoder" else weights_path("hml_vae"))
                model = make_codec(config, device, path=path)
                install_lora(model, settings["rank"], component=stage)
            geometry = None
            if settings.get("articulated"):
                geometry = rest_geometry(stage_records[0].geometry_path("rest_geometry"), device)
            loss = lambda rows, _: codec_loss(model, collate(rows, device), geometry)
            train_epochs(model, batches, loss, settings, epochs=settings["epochs"], groups=parameter_groups(model, settings))
            save_weights(target, tensor_state(model, merge=stage != "vae"))
        else:
            text = text or SentenceT5TextEncoder(device)
            learned_codec = destination / ("encoder.safetensors" if stage == "generator" else "vae.safetensors")
            path = codec_path or (learned_codec if learned_codec.is_file() else None)
            codec = make_codec(config, device, path=path).eval().requires_grad_(False)
            model = make_denoiser(config, codec.normalizer, device, path=upstream, initialize=upstream is not None)
            if stage == "timing" and upstream is None:
                model.load_state_dict(read_tensors(weights_path("hml")), strict=False)
            schedule = TokenwiseDDIM().to(device)
            reference = None
            if stage == "generator" and reference_weights is not None:
                reference = make_denoiser(config, codec.normalizer, device, path=reference_weights)
                reference.eval().requires_grad_(False)
            loss = lambda rows, update: diffusion_loss(
                model, codec, schedule, collate(rows, device), settings, config, text, update, reference=reference)
            spatial = settings.get("spatial_epochs", 0)
            if spatial:
                model.full_adapters.requires_grad_(False)
            start_state = tensor_state(model) if "average" in settings else None
            for _ in range(settings.get("repeat", 1)):
                ema = train_epochs(model, batches, loss, settings, epochs=settings["epochs"] - spatial,
                                   groups=parameter_groups(model, settings, transfer=stage == "generator"))
            if spatial:
                model.train_spatial_attention(settings["train_projection"])
                spatial_settings = dict(settings, learning_rate=settings["condition_rate"], auxiliary_rate=settings["condition_rate"])
                train_epochs(model, batches, loss, spatial_settings, epochs=spatial,
                             groups=parameter_groups(model, spatial_settings))
            state = tensor_state(model)
            if ema is not None:
                state.update({key: value.detach().cpu() for key, value in ema.items()})
            if start_state is not None:
                for key, value in state.items():
                    if value.is_floating_point():
                        state[key] = torch.lerp(start_state[key].double(), value.double(), settings["average"]).to(value.dtype)
            save_weights(target, state)
        initialize = None
