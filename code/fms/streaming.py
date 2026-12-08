"""One closed-loop update for motion, timed text, scenes, and reactions."""
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch

from fms.adaptation.scene.observations import rest_geometry, scene_context
from fms.checkpoints import make_codec, make_denoiser, read_tensors, weights_path
from fms.config import (
    FPS,
    FRAME_DIM,
    FUTURE_FRAMES,
    FUTURE_TOKENS,
    HISTORY_TOKENS,
    LATENT_DIM,
    WINDOW_FRAMES,
)
from fms.dfot.denoiser import instruction_timing
from fms.dfot.spatial_controls import empty_command, normalize_command, spatial_targets
from fms.dfot.token_diffusion import TokenwiseDDIM, inference_noise, sampling_levels
from fms.a3vae.attention_masks import latent_valid_from_frames
from fms.a3vae.future_decoder import CausalFutureDecoder
from fms.future_control_tto import CLEARANCE_JOINTS, refine_future, solve_future
from fms.inference_graph import CudaReplay, materialize_frozen_weights
from fms.manifests import instruction_duration, read_manifest, read_motion
from fms.motion.feedback import ground_supported_pose, retain_forecast
from fms.motion.rotations import rotation_6d_to_matrix
from fms.motion.skeleton import (
    PARENTS,
    constrain_bones_and_ground,
    estimate_bone_lengths,
    estimate_rest,
    forward_kinematics,
    rest_from_offsets,
    retarget_motion,
)
from fms.motion.window_geometry import WindowPlacement, fuse_position_velocity
from fms.text_encoders import SentenceT5TextEncoder


def as_batch(data, device):
    return {name: torch.as_tensor(value, device=device)[None] for name, value in data.items()}


def local_command(command, placement, device):
    value, mask, heading, heading_mask = command
    output, known, direction, directed = empty_command(1, device)
    count = len(value)
    value = value.copy()
    value[~mask[:, 132:138].all(-1), 132:138] = (1, 0, 0, 0, 1, 0)
    output[0, :count] = torch.as_tensor(placement.local(value), device=device)
    known[0, :count] = torch.as_tensor(mask, device=device)
    facing = heading @ placement.rotation[np.ix_([0, 2], [0, 2])].T
    direction[0, :count] = torch.as_tensor(facing, device=device)
    directed[0, :count] = torch.as_tensor(heading_mask, device=device)
    return output, known, direction, directed


def _build_guidance_table(by_level, device):
    if not by_level:
        return None
    pairs = sorted((int(k), float(v)) for k, v in by_level.items())
    table = torch.full((1000,), pairs[-1][1], dtype=torch.float32, device=device)
    for t in range(1000):
        val = pairs[0][1]
        for knot, weight in pairs:
            if t >= knot:
                val = weight
        table[t] = val
    return table


def _apply_cfg_rescale(guided, conditional, weight, future_valid, rescale, mode):
    if rescale <= 0.0:
        return guided
    valid = future_valid[..., None]
    if mode == "causal":
        divisor = (valid.cumsum(1) * LATENT_DIM).clamp_min(1)

        def causal_std(x):
            x = x.masked_fill(~valid, 0.0)
            m1 = x.sum(-1, keepdim=True).cumsum(1) / divisor
            m2 = x.square().sum(-1, keepdim=True).cumsum(1) / divisor
            return (m2 - m1.square()).clamp_min(0.0).sqrt()

        ratio = causal_std(conditional) / causal_std(guided).clamp_min(1e-6)
        active = (weight > 1.0) & valid
        factor = torch.where(active, rescale * ratio + (1.0 - rescale), torch.ones_like(ratio))
        return guided * factor
    divisor = (valid.sum(1, keepdim=True) * LATENT_DIM).clamp_min(1)

    def window_std(x):
        x = x.masked_fill(~valid, 0.0)
        m1 = x.sum((1, 2), keepdim=True) / divisor
        m2 = x.square().sum((1, 2), keepdim=True) / divisor
        return (m2 - m1.square()).clamp_min(0.0).sqrt()

    ratio = window_std(conditional) / window_std(guided).clamp_min(1e-6)
    active = (weight > 1.0) & valid
    factor = torch.where(active, rescale * ratio + (1.0 - rescale), torch.ones_like(ratio))
    return guided * factor


class _DraftBuffer:
    """Store recent raw future proposals (newest first) for latent temporal ensembling."""

    def __init__(self, capacity):
        self._drafts = deque(maxlen=capacity)

    def drafts(self):
        return tuple(self._drafts)

    def advance(self, proposal, commit):
        shifted = [draft[commit:] for draft in self._drafts if len(draft) > commit]
        self._drafts.clear()
        self._drafts.extend(shifted)
        if len(proposal) > commit:
            self._drafts.appendleft(proposal[commit:].copy())


def _lte_exact_ema_weights(valid, beta):
    newer_count = valid.to(torch.long).cumsum(dim=0) - 1
    older_exists = valid.flip(0).cumsum(dim=0).flip(0) > 1
    powers = float(beta) ** newer_count.clamp_min(0).to(torch.float32)
    weights = torch.where(older_exists, (1.0 - float(beta)) * powers, powers)
    return weights.masked_fill(~valid, 0.0)


class StreamingGenerator:
    def __init__(self, config, device, *, weights=None, codec=None, predictor=None, text=None, bone_offsets=None,
                 geometry=None, use_controls=True, text_profile=None):
        profiles = config.get("text_profiles", {})
        if text_profile is not None and (use_controls or text_profile not in profiles):
            raise ValueError("This text profile requires a matching text-only configuration.")
        text_only = not use_controls and "text_only_sampling" in config
        if text_only:
            profile = profiles.get(text_profile or "control", {})
            sampling = {**config["sampling"], **config["text_only_sampling"], **profile.get("sampling", {})}
            config = {**config, "sampling": sampling, "tto": {}}
            if weights is None and profile.get("requires_weights"):
                raise ValueError("The trained BABEL text profile requires --weights.")
        self.config = config
        self.settings = config["sampling"]
        self.kind = config["condition"]
        missing = [name for name in ("text_guidance", "control_guidance", "future")
                   if self.settings[name] is None]
        if missing:
            raise ValueError("Set sampling options " + ", ".join(missing))
        self.device = torch.device(device)
        self.codec = make_codec(config, self.device, path=codec).eval().requires_grad_(False)
        self.net = make_denoiser(config, self.codec.normalizer, self.device, path=weights).eval().requires_grad_(False)
        self.noise = TokenwiseDDIM().to(self.device)
        self._empty_targets = empty_command(1, self.device) if text_only else None
        self._noise_tables = None
        self._guidance_table = _build_guidance_table(self.settings.get("text_guidance_by_level"), self.device)
        self.lte_window = int(self.settings.get("lte_window", 1))
        self.lte_beta = float(self.settings.get("lte_beta", 0.72))
        self.separate_history = bool(self.settings.get("steer_with_current_history", False))
        base_alpha = float(self.settings.get("reweight_alpha", 1.0 if self.settings.get("balance_text_attention") else 0.0))
        branch_mode = self.settings.get("reweight_branch", "both")
        if branch_mode == "delta_only" and self.separate_history:
            self._reweight_branch_alphas = [0.0, base_alpha, base_alpha]
        elif branch_mode == "cond_only":
            self._reweight_branch_alphas = [0.0, 0.0, base_alpha] if self.separate_history else [0.0, base_alpha]
        elif self.settings.get("balance_text_attention"):
            self._reweight_branch_alphas = [base_alpha] * (3 if self.separate_history else 2)
        else:
            self._reweight_branch_alphas = None
        self.text = SentenceT5TextEncoder(self.device) if text is None else text
        self.empty = self.text([""])
        self.rest, self.parents = None, PARENTS
        if "scene" in config:
            if geometry is None:
                raise ValueError("This scene model requires rest geometry from dataset preparation.")
            self.rest, self.parents = rest_geometry(geometry, self.device)
        self.bone_offsets = bone_offsets
        if config.get("tto", {}).get("geometry") == "retargeted_xyz" and self.bone_offsets is not None:
            offsets = torch.as_tensor(self.bone_offsets, device=self.device, dtype=torch.float64)
            self.rest = rest_from_offsets(offsets, self.parents)
        self.pose = None
        self.pose_path = predictor or weights_path("samp_pose")
        self.pose_projection = None
        if use_controls and config.get("pose_projection"):
            from fms.motion.pose_projection import PoseProjection

            if self.bone_offsets is None:
                raise ValueError("Pose projection requires rest bone offsets")
            self.body_offsets = torch.as_tensor(self.bone_offsets, dtype=torch.float64, device="cpu")
            self.pose_projection = PoseProjection(**config["pose_projection"])
        self.capture_refinement = False
        self.cache_refinement_history = False
        self._refinement_replays = {}
        self._network_replay = None
        self._diffusion_replay = None
        self._scene_projection_replay = None
        self._denoiser_memory_replay = None
        self._memory_stages_by_carry = {}
        self._encoder_replay = None
        self._decoder_replay = None
        self._text_stream = None

    def enable_cuda_replay(self):
        """Prepare fixed-shape CUDA inference and fold frozen LoRA into the weights."""
        if self.device.type != "cuda":
            raise ValueError("CUDA replay requires a CUDA device")
        if self._network_replay is not None:
            return
        tto = self.config.get("tto") or {}
        # The stiff initial-root prior uses the native full decoder.
        self.cache_refinement_history = not tto.get("root_weight") and (
            tto.get("objective") == "pose" or tto.get("geometry") in ("fk", "retargeted_xyz")
        )
        materialize_frozen_weights(self.net)
        self._network_replay = CudaReplay(self.net.forward)
        self._noise_tables = [sampling_levels(self.settings, count, self.device)
                              for count in range(FUTURE_TOKENS + 1)]
        self.capture_refinement = True
        if self.lte_window > 1 or self.separate_history or self._guidance_table is not None:
            return
        self._text_stream = torch.cuda.Stream(device=self.device)
        self._text_stream.wait_stream(torch.cuda.current_stream(self.device))
        if isinstance(self.text, SentenceT5TextEncoder):
            with torch.cuda.stream(self._text_stream):
                exact_tokens = 0
                if tto.get("root_weight") or self.kind == "timing":
                    exact_tokens = self.settings.get("text_graph_token_limit", 32)
                elif tto.get("objective") == "pose":
                    exact_tokens = 48
                self.text.enable_cuda_replay(exact_token_limit=exact_tokens)
        self._encoder_replay = CudaReplay(lambda window, valid: self.codec._encode_valid(window, valid).mean)
        self._decoder_replay = CudaReplay(
            lambda latent, valid: self.codec._decode_valid(
                latent, valid, latent_valid_from_frames(valid, latent.shape[1])
            ).raw
        )
        self._diffusion_replay = CudaReplay(
            lambda *args, capture_boundary=None: self._denoise(
                *args, replay_network=False, capture_boundary=capture_boundary),
            chunked=bool(self.settings.get("ddim_graph_rounds")),
        )
        if hasattr(self.net, "prepare_diffusion_context"):
            self._scene_projection_replay = CudaReplay(self.net.prepare_diffusion_context)
            self._denoiser_memory_replay = CudaReplay(self.net.base.prepare_memory)
            for count in range(FUTURE_TOKENS + 1):
                stages = sampling_levels(self.settings, count, "cpu")[:-1, 0].tolist()
                first = tuple(stages.index(stage) for stage in stages)
                self._memory_stages_by_carry[count] = first if len(set(stages)) < len(stages) else None


    def _start_text(self, prompt):
        if self._text_stream is None:
            return None
        with torch.cuda.stream(self._text_stream):
            return self.text([prompt])

    def _join_text(self, words):
        if self._text_stream is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_stream(self._text_stream)
            words.record_stream(current)

    def pose_predictor(self):
        from fms.adaptation.scene.samp_pose import PosePredictor

        state = read_tensors(self.pose_path)
        statistics = {name: value for name, value in state.items() if "." not in name}
        pose = PosePredictor(statistics).to(self.device).eval().requires_grad_(False)
        pose.load_state_dict(state)
        return pose

    def tensor(self, data):
        return torch.as_tensor(data, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def step(self, history, retained, prompt, command, *, length, commit, elapsed=0., duration=1.,
             switch=False, update=0, scene=None, goal=None, actor=None,
             rest=None, bone_lengths=None, noise_seed=None,
             check_interrupt=None, interrupt_between_rounds=True):
        # Anchor the window to the last executed pelvis and yaw. Place
        # history and retained world-space motion in this frame before VAE encoding.
        settings = self.settings
        words = self._start_text(prompt)
        active_past = history[-3 * HISTORY_TOKENS:]
        past_frames = len(active_past) // 3 * 3
        active_past = active_past[-past_frames:] if past_frames else active_past[:0]
        placement = WindowPlacement.from_pose(history[-1] if len(history) else None, extrapolate=True)
        boundary = torch.tensor([past_frames // 3], device=self.device)
        frames = torch.arange(WINDOW_FRAMES, device=self.device)[None]
        slots = torch.arange(FUTURE_TOKENS, device=self.device)[None]
        history_valid = slots < boundary[:, None]
        future_valid = 3 * slots < length
        latent_shape = (1, FUTURE_TOKENS, LATENT_DIM)
        clean_history = torch.zeros(latent_shape, device=self.device)
        clean_future = torch.zeros_like(clean_history)
        if isinstance(retained, _DraftBuffer):
            drafts = retained.drafts()
            newest = drafts[0] if drafts else active_past[:0]
            carried_count = min(len(newest), length)
            local_plan = None
            k = len(drafts) if drafts else 1
            windows = np.zeros((k, WINDOW_FRAMES, FRAME_DIM), dtype=np.float32)
            carries = np.zeros((k,), dtype=np.int64)
            for age, draft in enumerate(drafts if drafts else (active_past[:0],)):
                plan = draft[:length]
                if past_frames and len(plan):
                    plan = plan.copy()
                    plan[0, 66:132] = plan[0, :66] - history[-1, :66]
                joined = np.concatenate((active_past, plan))
                if len(joined):
                    windows[age, :len(joined)] = placement.local(joined)
                carries[age] = len(plan)
            if past_frames or carries.any():
                obs = torch.as_tensor(windows, device=self.device)
                carry_t = torch.as_tensor(carries, device=self.device)
                valid_w = frames < (past_frames + carry_t[:, None])
                enc_all = self.codec._encode_valid(obs, valid_w).mean
                clean_history[:, :past_frames // 3] = enc_all[0:1, :past_frames // 3]
                futures = enc_all[:, past_frames // 3:past_frames // 3 + FUTURE_TOKENS]
                valid_d = 3 * slots < carry_t[:, None]
                weights_d = _lte_exact_ema_weights(valid_d, self.lte_beta)
                clean_future = (futures.masked_fill(~valid_d[..., None], 0.0) * weights_d[..., None]).sum(dim=0, keepdim=True)
                carried_tokens = int(valid_d.any(dim=0).sum().item())
            else:
                carried_tokens = 0
            physical_history = (self.tensor(placement.local(history[-2:]))[None]
                                if len(history) and not past_frames else self.tensor(windows[0:1, :past_frames]))
        else:
            carried_count = min(len(retained), length)
            plan = retained[:carried_count]
            if past_frames and carried_count:
                plan = plan.copy()
                plan[0, 66:132] = plan[0, :66] - history[-1, :66]
            joined = np.concatenate((active_past, plan))
            local = self.tensor(placement.local(joined) if len(joined) else joined)[None]
            local_history = local[:, :past_frames]
            local_plan = local[:, past_frames:] if carried_count else None
            physical_history = (self.tensor(placement.local(history[-2:]))[None]
                                if len(history) and not past_frames else local_history)
            carried_tokens = (carried_count + 2) // 3
            if past_frames or carried_count:
                window = torch.zeros((1, WINDOW_FRAMES, FRAME_DIM), device=self.device)
                window[:, :past_frames + carried_count] = local
                valid = frames < past_frames + carried_count
                if self._encoder_replay is None:
                    encoded = self.codec.encode(window, valid, sample_posterior=False).mean
                else:
                    encoded = self._encoder_replay(window, valid)
                clean_history[:, :past_frames // 3] = encoded[:, :past_frames // 3]
                clean_future[:, :carried_tokens] = encoded[:, past_frames // 3:past_frames // 3 + carried_tokens]

        targets = (local_command(command, placement, self.device) if self._empty_targets is None
                   else self._empty_targets)
        context, net_targets = None, targets
        if words is None:
            words = self.text([prompt])
        if self.kind == "timing":
            context = {"timing": instruction_timing(
                self.tensor([elapsed]), self.tensor([duration]), clamp=bool(settings.get("clamp_timing", False))
            )}
            if self._reweight_branch_alphas is not None:
                context["reweight_branch_alphas"] = self._reweight_branch_alphas
            if self.separate_history:
                inst_tokens = max(0, int(elapsed * FPS / 3 + 1e-6))
                context["steer_history_valid"] = history_valid & (slots >= boundary[:, None] - inst_tokens)
        if self.kind in ("joint_scene", "scene"):
            pelvis = history[-1, :3] if len(history) else placement.origin
            axes = self.config.get("scene", {}).get("goal_axes", (0, 1, 2))
            scene_device = self.device if self._network_replay is not None else None
            context = as_batch(scene_context(scene, placement, pelvis, goal, elapsed, axes,
                                             device=scene_device), self.device)
            if self.pose is not None:
                self._join_text(words)
                from fms.adaptation.scene.samp_pose import (
                    pose_commands,
                    scene_dimensions,
                )

                past_pose = self.tensor(placement.local(history[-4:]))[None] if len(history) else physical_history
                size = self.tensor(scene_dimensions(scene))[None]
                net_targets = pose_commands(self.pose, targets, past_pose, words, size, length)
        if self.kind == "partner":
            # Online actor observations end before the execution boundary.
            # Transform them into the reactor's window coordinates.
            actor_end = past_frames
            observed = min(len(actor), actor_end) if actor is not None else 0
            actor_raw = torch.zeros((1, WINDOW_FRAMES, FRAME_DIM), device=self.device)
            if observed:
                actor_raw[:, actor_end - observed:actor_end] = self.tensor(placement.local(actor[-observed:]))
            context = {"actor": actor_raw, "actor_valid": (frames >= actor_end - observed) & (frames < actor_end)}
        if self._empty_targets is None:
            net_targets = normalize_command(net_targets, self.codec.normalizer)
        prepared_context = None
        if self._network_replay is not None:
            split = settings["text_guidance"] != settings["control_guidance"] and (
                net_targets[1].any().item() or net_targets[3].any().item()
            )
            if context is not None and hasattr(self.net, "prepare_inference_context"):
                branches = 3 if split else 2
                replicate = lambda value: torch.cat((value,) * branches)
                prepared_context = self.net.prepare_inference_context(
                    {name: replicate(value) for name, value in context.items()}, replicate(boundary)
                )
        else:
            split = None
        self._join_text(words)

        # Retained-future streaming re-noises the aligned posterior means.
        # Sample Gaussian noise for new slots and reuse history noise across rounds.
        table_carry = 0 if (switch and settings.get("renoise_forecast_after_text", False)) else carried_tokens
        table = (sampling_levels(settings, table_carry, self.device) if self._noise_tables is None
                 else self._noise_tables[table_carry])
        noise, history_noise = inference_noise(clean_future, noise_seed)
        noise = noise * settings["future_noise_std"]
        noised = self.noise.corrupt(clean_future, noise, table[0][None])
        noisy = torch.where((slots < carried_tokens)[..., None], noised, noise)
        denoise_args = (noisy, table, clean_history, history_noise, history_valid, future_valid,
                        words, boundary, net_targets, prepared_context, split, context,
                        self._memory_stages_by_carry.get(carried_tokens))
        replay_all = (self._diffusion_replay is not None
                      and (check_interrupt is None or not interrupt_between_rounds or self._diffusion_replay.chunked))
        if replay_all:
            if check_interrupt is not None:
                check_interrupt()
            noisy = self._diffusion_replay(
                *denoise_args, check_interrupt=check_interrupt if interrupt_between_rounds else None
            )
        else:
            noisy = self._denoise(*denoise_args, check_interrupt=check_interrupt)

        valid_length = FUTURE_FRAMES if self.kind == "joint_scene" else length
        decoded_valid = frames < past_frames + valid_length
        prefix_latents = clean_history[:, :past_frames // 3]

        def decode(latents):
            combined = torch.cat((prefix_latents, latents), 1)
            zeros = combined.new_zeros(1, 30 - combined.shape[1], LATENT_DIM)
            return self.codec.decode(torch.cat((combined, zeros), 1), decoded_valid).raw[
                :, past_frames:past_frames + FUTURE_FRAMES]

        tto = self.config.get("tto")
        clearance = None
        if scene is not None and tto and tto.get("scene_weight"):
            clearance = scene.clearance(placement, self.device)
        replay = None
        selected_joints = None
        short_history = tto and tto["geometry"] == "retargeted_xyz" and self.cache_refinement_history
        if (tto and self.capture_refinement and length == FUTURE_FRAMES
                and (past_frames == 3 * HISTORY_TOKENS or short_history)):
            shape = past_frames, commit
            replay = self._refinement_replays.get(shape)
            if replay is None:
                replay = self._refinement_replay(past_frames, commit, tto)
                self._refinement_replays[shape] = replay
            if clearance is not None:
                clearance = clearance[0], self.tensor(clearance[1])
            if tto["objective"] == "scene":
                # Only constrained joints and the collision skeleton contribute to FK losses.
                spatial = command[1][:length, :132].reshape(-1, 2, 22, 3)
                constrained = set(np.flatnonzero(spatial.any(axis=(0, 1, 3))).tolist())
                if clearance is not None:
                    constrained.update(CLEARANCE_JOINTS)
                selected_joints = tuple(sorted(constrained))
        if check_interrupt is not None:
            check_interrupt()
        optimized = refine_future(noisy, clean_future[:, :carried_tokens], decode, targets, physical_history, tto,
                           length=length, commit=commit, update=update,
                           rest=rest if self.rest is None else self.rest, parents=self.parents,
                           clearance=clearance, carried_motion=local_plan, bone_lengths=bone_lengths,
                           replay=replay, history_latents=prefix_latents,
                           check_interrupt=check_interrupt if interrupt_between_rounds else None,
                           selected_joints=selected_joints)
        # Fuse decoded world-space positions and incoming displacements.
        # Recompute displacements from the positions that will be stored.
        if check_interrupt is not None:
            check_interrupt()
        if self._decoder_replay is None:
            raw = decode(optimized.detach())
        else:
            combined = torch.cat((prefix_latents, optimized.detach()), 1)
            padding = combined.new_zeros(1, 30 - combined.shape[1], LATENT_DIM)
            raw = self._decoder_replay(torch.cat((combined, padding), 1), decoded_valid)[:, past_frames:]
        world = placement.world(raw[0, :length].cpu().numpy())
        if self._decoder_replay is None:
            world = fuse_position_velocity(self.tensor(world)[None], self.tensor(history[-1:])[None])[0].cpu().numpy()
        else:
            anchor = torch.as_tensor(history[-1:], dtype=torch.float32)
            world = fuse_position_velocity(torch.from_numpy(world)[None], anchor[None])[0].numpy()
        if self.pose_projection is not None:
            if check_interrupt is not None:
                check_interrupt()
            world = retarget_motion(world, history, self.body_offsets, commit, self.parents)
            world = self.pose_projection(world, history, command[0][:length], command[1][:length], commit)
        if settings.get("stabilize_stance"):
            world = ground_supported_pose(world, history, lower_toe_contacts=settings.get("lower_toe_contacts", True))
        return world

    def _denoise(self, noisy, table, clean_history, history_noise, history_valid, future_valid,
                 words, boundary, net_targets, prepared_context, split, context,
                 memory_stages, *, check_interrupt=None, replay_network=True,
                 capture_boundary=None):
        settings = self.settings
        fixed_guidance = None
        if self._scene_projection_replay is not None and prepared_context is not None:
            repeated_words, commands = self._guidance_inputs(words, net_targets, split)
            prepare = self._scene_projection_replay if replay_network else self.net.prepare_diffusion_context
            prepared_context = prepare(prepared_context, repeated_words, commands)
            fixed_guidance = repeated_words, commands
        projected = {}
        hl = torch.full_like(history_valid, settings["history_noise"], dtype=torch.long)
        if "latest_history_noise" in settings:
            slots = torch.arange(FUTURE_TOKENS, device=self.device)[None]
            hl = torch.where(slots == boundary[:, None] - 1, settings["latest_history_noise"], hl)
        past = self.noise.corrupt(clean_history, history_noise, hl).masked_fill(~history_valid[..., None], 0)
        for round_index, (level, next_level) in enumerate(zip(table[:-1], table[1:])):
            if check_interrupt is not None:
                check_interrupt()
            round_context = prepared_context
            if fixed_guidance is not None and memory_stages is not None:
                slot = memory_stages[round_index]
                if slot == round_index:
                    prepare = self._denoiser_memory_replay if replay_network else self.net.base.prepare_memory
                    repeated_words, commands = fixed_guidance
                    branches = len(repeated_words)
                    replicate = lambda value: torch.cat((value,) * branches)
                    projected[slot] = prepare(replicate(level[None]), replicate(past), repeated_words,
                                              replicate(hl), replicate(history_valid), commands)
                round_context = {**prepared_context, "denoiser_memory": projected[slot]}
            prediction = self._guided(
                noisy, level[None], past, words, hl, history_valid, future_valid,
                boundary, net_targets, context, prepared_context=round_context, split=split,
                replay_network=replay_network, fixed_guidance=fixed_guidance,
            )
            moved = self.noise.ddim_step(noisy, prediction, level[None], next_level[None])
            noisy = torch.where((level == next_level)[None, :, None], noisy, moved)
            noisy = noisy.masked_fill(~future_valid[..., None], 0)
            completed = round_index + 1
            if (capture_boundary is not None and completed < len(table) - 1
                    and completed % settings["ddim_graph_rounds"] == 0):
                capture_boundary()
        return noisy

    def _refinement_replay(self, history_frames, commit, settings):
        valid = torch.arange(WINDOW_FRAMES, device=self.device)[None] < history_frames + FUTURE_FRAMES
        latent_valid = latent_valid_from_frames(valid, 30)
        cache = None
        if self.cache_refinement_history:
            channels = 132 if settings["objective"] == "pose" else 264
            cache = CausalFutureDecoder(self.codec, history_frames, channels, future_frames=FUTURE_FRAMES)

        def refine(initial, carried, command, history, rest, clearance, retained, bones, prefix,
                   retained_frames, steps, selected_joints, *, capture_boundary=None):
            prefix_context = cache.prepare(prefix) if cache is not None else None

            def decode(latents):
                if cache is not None:
                    return cache(latents, prefix_context)
                raw = self.codec._decode_valid(torch.cat((prefix, latents), 1), valid, latent_valid).raw
                return raw[:, history_frames:history_frames + FUTURE_FRAMES]

            return solve_future(
                initial, carried, decode, command, history, settings, length=FUTURE_FRAMES,
                commit=commit, steps=steps, rest=rest, parents=self.parents,
                clearance=clearance, carried_motion=retained, bone_lengths=bones, captured=True,
                retained_frames=retained_frames, capture_boundary=capture_boundary, selected_joints=selected_joints,
            )

        return CudaReplay(refine, chunked=True)

    def _guidance_inputs(self, text, command, split):
        empty = tuple(torch.zeros_like(value) for value in command)
        commands = tuple(torch.cat((zero, zero, value) if split else (zero, value))
                         for zero, value in zip(empty, command))
        words = torch.cat((self.empty, text, text) if split else (self.empty, text))
        return words, commands

    def _guided(self, noisy, levels, past, text, hl, history_valid, future_valid,
                boundary, command, context, *, prepared_context=None, split=None, replay_network=True,
                fixed_guidance=None):
        # CFG uses eps_empty + w_text * (eps_text - eps_empty)
        # + w_control * (eps_joint - eps_text). All branches share the task observations.
        settings = self.settings
        if self.separate_history and context is not None and "steer_history_valid" in context:
            branch_count = 3
            repeat = lambda x: torch.cat((x,) * branch_count)
            words = torch.cat((self.empty, self.empty, text))
            commands = tuple(repeat(torch.zeros_like(value)) for value in command)
            relevant = context["steer_history_valid"]
            visible = torch.cat((history_valid, relevant, relevant))
            ctx = {"timing": repeat(context["timing"])}
            if "reweight_branch_alphas" in context:
                ctx["reweight_branch_alphas"] = context["reweight_branch_alphas"]
            predictions = self.net(repeat(noisy), repeat(levels), repeat(past), words, repeat(hl),
                                   visible, repeat(future_valid), repeat(boundary), commands, ctx)
            empty_pred, prior_pred, text_pred = predictions.chunk(3)
            if self._guidance_table is None:
                weight = torch.full((*levels.shape, 1), float(settings["text_guidance"]),
                                    device=text_pred.device, dtype=text_pred.dtype)
            else:
                weight = self._guidance_table[levels.clamp_min(0)][..., None].to(text_pred.dtype)
            guided = empty_pred + weight * (text_pred - prior_pred)
            return _apply_cfg_rescale(guided, text_pred, weight, future_valid,
                                      float(settings.get("rescale", 0.0)), settings.get("rescale_mode", "window"))

        wg, wc = settings["text_guidance"], settings["control_guidance"]
        if split is None:
            split = wg != wc and (command[1].any().item() or command[3].any().item())
        branch_count = 3 if split else 2
        repeat = lambda x: torch.cat((x,) * branch_count)
        words, commands = self._guidance_inputs(text, command, split) if fixed_guidance is None else fixed_guidance
        contexts = prepared_context
        if context is not None and contexts is None:
            contexts = {name: (value if name == "reweight_branch_alphas" else repeat(value))
                        for name, value in context.items()}
        replay = self._network_replay if replay_network else None
        if hasattr(self.net, "prepare_inference_context") and prepared_context is None:
            replay = None
        network = self.net if replay is None else replay
        predictions = network(repeat(noisy), repeat(levels), repeat(past), words, repeat(hl),
                              repeat(history_valid), repeat(future_valid), repeat(boundary), commands, contexts)
        unconditional, *conditioned = predictions.chunk(branch_count)
        conditional = conditioned[-1]
        if self._guidance_table is not None and not split:
            weight = self._guidance_table[levels.clamp_min(0)][..., None].to(conditional.dtype)
            guided = unconditional + weight * (conditional - unconditional)
            return _apply_cfg_rescale(guided, conditional, weight, future_valid,
                                      float(settings.get("rescale", 0.0)), settings.get("rescale_mode", "window"))
        guided = unconditional + wg * (conditioned[0] - unconditional)
        if split:
            guided = guided + wc * (conditional - conditioned[0])
        rescale = float(settings.get("rescale", 0.0))
        if rescale > 0.0:
            weight = torch.full((*levels.shape, 1), float(wg), device=conditional.device, dtype=conditional.dtype)
            guided = _apply_cfg_rescale(guided, conditional, weight, future_valid,
                                        rescale, settings.get("rescale_mode", "window"))
        return guided

    def run(self, reference, instructions, command, prefix, *, output_frames=None,
            scene=None, goal=None, actor=None, noise_seed=None):
        # Seed the stream with the observed prefix. Each update appends
        # committed motion and carries the remaining plan to the next update.
        history = np.array(reference[:prefix], dtype=np.float32, copy=True)
        total_frames = len(reference) if output_frames is None else output_frames
        retained = _DraftBuffer(self.lte_window) if self.lte_window > 1 else history[:0]
        position, update = prefix, 0
        previous_instruction = None
        rest, bone_lengths = self.rest, None
        bone_offsets = self.bone_offsets
        tto = self.config.get("tto", {})
        controlled = command[1].any() or command[3].any()
        if self.kind == "joint_scene" and controlled and self.pose is None:
            self.pose = self.pose_predictor()
        if len(history) and rest is None and tto.get("geometry") == "fk" and controlled:
            rest = estimate_rest(self.tensor(history), self.parents)
        if len(history) and self.pose is not None:
            bone_lengths = estimate_bone_lengths(self.tensor(history), self.parents)
        while position < total_frames:
            instruction = next(row for row in instructions if row["end"] > position)
            switched = previous_instruction is not None and instruction is not previous_instruction
            previous_instruction = instruction
            # Supply controls for the complete prediction window.
            # An instruction boundary limits only the frames committed now.
            count = min(FUTURE_FRAMES, total_frames - position)
            commit = min(self.settings["commit"], instruction["end"] - position, count)
            planned = self.step(
                history, retained, instruction["text"], tuple(array[position:position + count] for array in command),
                length=count, commit=commit, elapsed=(position - instruction.get("clock_start", instruction["start"])) / FPS,
                duration=instruction_duration(instruction),
                switch=switched, update=update, scene=scene, goal=instruction.get("goal", goal),
                actor=None if actor is None else actor[:position], rest=rest, bone_lengths=bone_lengths,
                noise_seed=None if noise_seed is None else noise_seed + position,
            )
            if (self.kind == "timing" and self.pose_projection is None
                    and not self.settings.get("stabilize_stance")):
                # Reuse one set of bone lengths and recompute incoming
                # displacements after skeleton and ground correction.
                if bone_offsets is None:
                    skeleton = estimate_rest(self.tensor(planned[:commit]), self.parents)
                    bone_offsets = (skeleton - skeleton[list(self.parents)]).cpu().numpy()
                planned = constrain_bones_and_ground(planned, history, bone_offsets, self.parents)
            history = np.concatenate((history, planned[:commit]), 0)
            retained = self.retain(retained, planned, commit)
            position += commit
            update += 1
        return history, rest

    def retain(self, previous, proposal, commit):
        if isinstance(previous, _DraftBuffer):
            previous.advance(proposal, commit)
            return previous
        return retain_forecast(previous, proposal, commit, self.settings.get("retained_weight", 0.))

    @torch.no_grad()
    def joints(self, motion, rest):
        motion = self.tensor(motion)
        if rest is None:
            rest = estimate_rest(motion[:FPS], self.parents)
        rotation = rotation_6d_to_matrix(motion[:, 132:264].reshape(-1, 22, 6))
        return forward_kinematics(motion[:, :3], rotation, rest, self.parents)[0].cpu().numpy()


def generate(config, manifest, output, device, *, split="test", cold=False, weights=None,
             codec=None, predictor=None, seed=1234, use_controls=True, text_profile=None,
             bone_offsets=None, text=None, cuda_replay=False, valid_length=False):
    torch.manual_seed(seed)
    records = read_manifest(manifest, split=split, default_dataset=config["dataset"])
    evaluation = config["evaluation"]
    continuation = None if valid_length else evaluation.get("continuation_frames")
    tasks = []
    for record in records:
        if record.data["dataset"] != config["dataset"]:
            continue
        start, end = record.bounds
        if end - start < evaluation["min_frames"]:
            continue
        if config["condition"] != "timing":
            end = min(end, start + evaluation["max_frames"])
        if evaluation.get("paired"):
            for role in (0, 1):
                text_role = -1 if evaluation.get("conditioning_text") == "interaction" else role
                tasks.append((record, start, end, role, record.conditioning_text(text_role)))
        else:
            texts = (record.captions if evaluation["captions"] == "each"
                     else [record.conditioning_text()])
            tasks.extend((record, start, end, -1, text) for text in texts)
    if not tasks:
        raise ValueError("No eligible input annotations")
    example = tasks[0][0]
    geometry = example.geometry_path("rest_geometry") if config.get("scene", {}).get("geometry") else None
    if config["condition"] == "timing" and bone_offsets is None:
        bone_offsets = np.load(example.geometry_path("bone_offsets"), allow_pickle=False)
    generator = StreamingGenerator(config, device, weights=weights, codec=codec, predictor=predictor,
                                   bone_offsets=bone_offsets, geometry=geometry, text=text,
                                   use_controls=use_controls, text_profile=text_profile)
    if cuda_replay:
        generator.enable_cuda_replay()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    filenames = [f"motion_{index:06d}.npz" for index in range(len(tasks))]
    index_file = output / "index.json"
    pending = index_file.with_suffix(".tmp")
    pending.write_text(json.dumps({"motions": filenames}, indent=2) + "\n", encoding="utf-8")
    pending.replace(index_file)
    for name, (record, start, end, role, prompt) in zip(filenames, tasks):
        reference = record.motion[start:end]
        prefix = 0 if cold else evaluation["prefix_frames"]
        output_frames = len(reference) if continuation is None else prefix + continuation
        if config["condition"] == "timing":
            instructions = [dict(row, start=row["start"] - start, end=row["end"] - start)
                            for row in record.instructions()]
            for instruction in instructions:
                if "clock_start" in instruction:
                    instruction["clock_start"] -= start
        else:
            clock_origin = int(record.data.get("clock_start", start)) - start
            instructions = [dict(start=clock_origin, end=output_frames, text=prompt)]
        command = tuple(value[:min(len(reference), output_frames)] for value in record.targets())
        if output_frames > len(reference):
            # Spatial goals exist only on annotated frames. Continue generation
            # after the reference ends with empty target slots.
            tail = ((0, output_frames - len(reference)), (0, 0))
            command = tuple(np.pad(value, tail) for value in command)
        if not use_controls:
            command = tuple(np.zeros_like(value) for value in command)
        actor = None if role < 0 else reference[:, 1 - role]
        ego = reference if role < 0 else reference[:, role]
        if record.data.get("reference_xyz"):
            if prefix:
                raise ValueError("A BABEL XYZ reference uses empty initial history")
            ego = np.empty((0, FRAME_DIM), dtype=np.float32)
        scene, goal = record.scene_at(max(start, start + prefix - 1))
        if goal is None and record.data.get("pelvis_trajectory"):
            goal = record.data["pelvis_trajectory"][-1]["position"]
        seed_offset = record.data.get("seed_offset")
        motion, rest = generator.run(ego, instructions, command, prefix, output_frames=output_frames,
                                     scene=scene, goal=goal, actor=actor,
                                     noise_seed=None if seed_offset is None else seed + seed_offset)
        generated = motion
        if role >= 0:
            generated = np.array(reference, copy=True)
            generated[:, role] = motion
        captions = [prompt]
        if evaluation["captions"] == "references":
            captions = record.captions
        elif evaluation.get("paired") and evaluation["captions"] == "first":
            # Score both participant directions with the same interaction caption.
            captions = record.captions[:1]
        scoring_mask = command[1].copy()
        if record.data.get("pelvis_trajectory"):
            knots = {point["frame"] - start for point in record.data["pelvis_trajectory"]}
            for frame in range(len(scoring_mask)):
                if frame not in knots:
                    scoring_mask[frame, :3] = False
        payload = dict(generated=generated, reference=reference, captions=np.asarray(captions),
                       role=role, prefix=prefix, control_value=command[0], control_mask=scoring_mask)
        if continuation is not None:
            payload["fixed_continuation"] = True
        if evaluation.get("geometry") == "fk":
            payload["generated_joints"] = generator.joints(motion, rest)
            payload["reference_joints"] = generator.joints(ego, rest)
        elif config.get("tto", {}).get("geometry") == "fk" and command[1].any():
            payload["control_joints"] = generator.joints(motion, rest)
        if config["condition"] == "timing":
            payload.update(instruction_start=np.asarray([row["start"] for row in instructions]),
                           instruction_end=np.asarray([row["end"] for row in instructions]),
                           instruction_text=np.asarray([row.get("retrieval_caption", row["text"])
                                                        for row in instructions]))
            if all("start60" in row and "end60" in row for row in instructions):
                payload["instruction_clock60"] = np.asarray(
                    [[row["start60"], row["end60"]] for row in instructions], dtype=np.int64
                )
            if "action_reference" in record.data:
                with np.load(record.folder / record.data["action_reference"], allow_pickle=False) as actions:
                    payload.update(action_motion=actions["motion"], action_lengths=actions["lengths"])
        prediction = output / name
        pending = prediction.with_suffix(".tmp")
        with pending.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        pending.replace(prediction)
    return len(filenames)


def infer(config, output, device, *, prompt, frames, prefix=None, targets=None, weights=None,
          codec=None, text_profile=None, cuda_replay=False, seed=1234):
    """Generate a single continuous motion clip from a text prompt and optional spatial targets."""
    history = read_motion(Path(prefix)) if prefix is not None else np.empty((0, FRAME_DIM), dtype=np.float32)
    if not np.isfinite(history).all():
        raise ValueError("The observed history contains nonfinite values.")
    points = json.loads(Path(targets).read_text(encoding="utf-8")) if targets is not None else ()
    total = len(history) + frames
    command = spatial_targets(total, points)
    use_controls = bool(command[1].any() or command[3].any())
    if text_profile is not None and use_controls:
        raise ValueError("--text-profile applies only when no spatial targets are supplied.")
    generator = StreamingGenerator(config, device, weights=weights, codec=codec,
                                   use_controls=use_controls, text_profile=text_profile)
    if cuda_replay:
        generator.enable_cuda_replay()
    instructions = [dict(start=len(history), end=total, text=prompt)]
    motion, _ = generator.run(history, instructions, command, len(history), output_frames=total, noise_seed=seed)
    if not np.isfinite(motion).all():
        raise FloatingPointError("Nonfinite motion")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as destination:
        np.save(destination, motion, allow_pickle=False)
    return output
