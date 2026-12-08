"""Causal diffusion forcing with independently timed history and future tokens."""
import math

import torch
from torch import nn

from fms.config import DFOT_ARCHITECTURE, FUTURE_FRAMES, FUTURE_TOKENS, LATENT_DIM
from fms.dfot.skip_transformer import LearnedPositions, SkipDecoder, TimeEmbedding


class ControllableDFoT(nn.Module):
    def __init__(self, *, timing=False, balance_text_attention=False, reweight_blocks="late",
                 reweight_alpha=None, reweight_min_level=None):
        super().__init__()
        self.balance_text_attention = bool(balance_text_attention)
        self.reweight_blocks = reweight_blocks
        self.reweight_alpha = float(reweight_alpha) if reweight_alpha is not None else (
            1.0 if self.balance_text_attention else 0.0
        )
        self.reweight_min_level = None if reweight_min_level is None else int(reweight_min_level)
        model = DFOT_ARCHITECTURE
        width = model["hidden"]
        self.latent_pre = nn.Linear(LATENT_DIM, width)
        self.latent_post = nn.Linear(width, LATENT_DIM)
        self.prefix_proj = nn.Linear(LATENT_DIM, width)
        self.time_embedding = TimeEmbedding(width)
        self.emb_proj = nn.Sequential(nn.Identity(), nn.Linear(768, width))
        self.query_pos = LearnedPositions(width)
        self.decoder = SkipDecoder(width, model["heads"], model["layers"], model["ff"])
        self.df_future_time = nn.Linear(width, width, bias=False)
        self.df_prefix_time = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.df_future_time.weight)
        nn.init.zeros_(self.df_prefix_time.weight)
        self.control = nn.Linear(600, width)
        self.boundary = nn.Embedding(21, width)
        self.register_buffer("causal", torch.ones(FUTURE_TOKENS, FUTURE_TOKENS, dtype=torch.bool).triu(1), persistent=False)
        if timing:
            self.prompt_progress = nn.Sequential(nn.Linear(12, width), nn.SiLU(), nn.Linear(width, width))
            nn.init.zeros_(self.prompt_progress[-1].weight)
            nn.init.zeros_(self.prompt_progress[-1].bias)

    def control_tokens(self, command, dtype):
        # Each frame contributes [normalized target, feature mask, heading,
        # heading mask, one-hot frame index]. Mask inactive slots in attention.
        values, mask, heading, heading_mask = command
        active = mask.any(-1) | heading_mask.any(-1)
        frame_code = torch.eye(FUTURE_FRAMES, device=values.device, dtype=dtype)[None]
        features = torch.cat((values, mask, heading, heading_mask, frame_code * active[..., None]), -1)
        return self.control(features.to(dtype)), active

    def _memory(self, timestep, history, words, history_levels, history_valid, command, dtype):
        history_time = self.time_embedding(history_levels, history.dtype)
        history_time = history_time.masked_fill((history_levels < 0)[..., None], 0)
        position = self.query_pos.pe[:, 0]
        past = self.prefix_proj(history) + self.df_prefix_time(history_time) + position[:history.shape[1]]
        commands, command_valid = self.control_tokens(command, dtype)
        text = self.emb_proj(words[:, None] if words.ndim == 2 else words)
        memory = torch.cat((timestep[:, None], text, past, commands), 1)
        always_valid = torch.ones((len(history), 1 + text.shape[1]), dtype=torch.bool, device=history.device)
        memory_valid = torch.cat((always_valid, history_valid, command_valid), 1)
        return memory.transpose(0, 1), ~memory_valid

    def _reweight_masks(self, padding, levels, dtype, branch_alphas=None):
        """Build key-padding or per-slot attention bias for balanced text attention."""
        if not self.balance_text_attention and self.reweight_alpha == 0.0 and not branch_alphas:
            return None, None, None, None
        batch_total, mem_len = padding.shape
        if branch_alphas is not None:
            per_branch = batch_total // len(branch_alphas)
            alpha_vec = torch.cat([
                torch.full((per_branch,), float(a), device=padding.device, dtype=dtype)
                for a in branch_alphas
            ])
        else:
            alpha_vec = torch.full((batch_total,), self.reweight_alpha, device=padding.device, dtype=dtype)
        if not alpha_vec.any().item():
            return None, None, None, None

        other_count = (~padding).sum(1) - 1
        log_ratio = other_count.float().clamp_min(1.0).log().to(dtype)
        apply_all = self.reweight_blocks == "all"

        if self.reweight_min_level is None:
            bias = torch.zeros_like(padding, dtype=dtype).masked_fill(padding, -torch.inf)
            bias[:, 1] = alpha_vec * log_ratio
            early_pad = bias if apply_all else None
            return early_pad, bias, None, None

        heads = self.decoder.middle_block.multihead_attn.num_heads
        slot_w = (levels >= self.reweight_min_level).to(dtype)
        attn_bias = torch.zeros((batch_total, FUTURE_TOKENS, mem_len), device=padding.device, dtype=dtype)
        attn_bias = attn_bias.masked_fill(padding[:, None, :], -torch.inf)
        attn_bias[:, :, 1] = (alpha_vec * log_ratio)[:, None] * slot_w
        mask = attn_bias[:, None, :, :].expand(-1, heads, -1, -1).reshape(batch_total * heads, FUTURE_TOKENS, mem_len)
        early_mask = mask if apply_all else None
        return None, None, early_mask, mask

    def prepare_memory(self, levels, history, words, history_levels, history_valid, command):
        timestep = self.time_embedding(levels[:, 0], history.dtype)
        memory, padding = self._memory(
            timestep, history, words, history_levels, history_valid, command, history.dtype
        )
        early_pad, late_pad, _, _ = self._reweight_masks(padding, levels, memory.dtype)
        return self.decoder.prepare_memory(memory, padding, early_padding=early_pad, late_padding=late_pad)

    def forward(self, noisy, levels, history, words, history_levels, history_valid,
                future_valid, boundary, command, context=None):
        # Future self-attention at query q reads motion keys r <= q.
        # Cross-attention reads text, time, valid history, and all active targets.
        timestep = self.time_embedding(levels[:, 0], noisy.dtype)
        future_time = self.time_embedding(levels, noisy.dtype)
        query = self.latent_pre(noisy)
        if context is not None and "timing" in context:
            query = query + self.prompt_progress(context["timing"]).to(query.dtype)
        query = query + self.df_future_time(future_time - timestep[:, None])
        # Query q is token a + q in the VAE window, where a is the history length.
        positions = boundary[:, None] + torch.arange(FUTURE_TOKENS, device=noisy.device)
        position = self.query_pos.pe[:, 0]
        query = query + position[positions] + self.boundary(boundary)[:, None]
        projected = context.get("denoiser_memory") if context is not None else None
        branch_alphas = context.get("reweight_branch_alphas") if context is not None else None
        memory_mask = early_pad = late_pad = early_mask = late_mask = None
        if projected is None:
            memory, padding = self._memory(timestep, history, words, history_levels, history_valid, command, noisy.dtype)
            if words.ndim == 3:
                # During paired-instruction training, each future query reads
                # its own caption alongside the shared time, history and targets.
                memory_mask = torch.zeros(FUTURE_TOKENS, len(memory), dtype=torch.bool, device=noisy.device)
                memory_mask[:, 1:1 + FUTURE_TOKENS] = ~torch.eye(FUTURE_TOKENS, dtype=torch.bool, device=noisy.device)
            else:
                early_pad, late_pad, early_mask, late_mask = self._reweight_masks(
                    padding, levels, memory.dtype, branch_alphas=branch_alphas
                )
        else:
            memory = padding = None
        output = self.decoder(
            query.transpose(0, 1), memory, causal=self.causal,
            future_padding=~future_valid,
            memory_padding=None if (early_mask is not None and late_mask is not None) else padding,
            projected=projected,
            early_memory_padding=None if early_mask is not None else early_pad,
            late_memory_padding=None if late_mask is not None else late_pad,
            memory_mask=memory_mask,
            early_memory_mask=early_mask,
            late_memory_mask=late_mask,
        )
        return self.latent_post(output).transpose(0, 1).float().masked_fill(~future_valid[..., None], 0)


def instruction_timing(elapsed, duration, *, clamp=False):
    """Encode instruction phase and duration at the midpoint of each future token."""
    midpoint = elapsed[:, None] + (torch.arange(FUTURE_TOKENS, device=elapsed.device) + 0.5) / 10
    if clamp:
        midpoint = torch.minimum(midpoint, duration[:, None])
    return timing_features(midpoint, duration[:, None].expand_as(midpoint))


def timing_features(midpoint, duration):
    phase = midpoint / duration
    # Scale seconds before the timing projection.
    values = [phase, 1 - phase, torch.log1p(duration) / math.log(11),
              midpoint / 10, (duration - midpoint) / 10, duration.reciprocal()]
    for harmonic in (1, 2, 4):
        angle = 2 * math.pi * harmonic * phase
        values.extend((angle.sin(), angle.cos()))
    return torch.stack(values, -1)
