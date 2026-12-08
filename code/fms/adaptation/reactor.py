"""Partner observation memory for the online actor–reactor setting."""
import math

import torch
from torch import nn

from fms.adaptation.lora import install_lora
from fms.config import FUTURE_TOKENS, WINDOW_FRAMES


def actor_attention_masks(boundary):
    # Actor frames before 3a attend within the observed prefix. Later actor
    # frames use causal attention. Future query q reads valid actor frames v < 3(a + q).
    frame = torch.arange(WINDOW_FRAMES, device=boundary.device)
    past = frame[None] < 3 * boundary[:, None]
    blocked = frame[None, :] > frame[:, None]
    blocked = blocked[None] & ~(past[:, :, None] & past[:, None, :])
    partner = torch.ones(len(boundary), WINDOW_FRAMES + 1, WINDOW_FRAMES + 1,
                         dtype=torch.bool, device=frame.device)
    partner[:, 1:, 1:] = blocked
    partner[:, :, 0] = False
    query_start = 3 * (boundary[:, None] + torch.arange(FUTURE_TOKENS, device=frame.device))
    positions = torch.cat((frame.new_full((1,), -1), frame))
    return partner, positions[None, None] >= query_start[:, :, None]


class ActorEncoder(nn.Module):
    def __init__(self, normalizer):
        super().__init__()
        self.register_buffer("mean", normalizer.mean.detach().clone())
        self.register_buffer("std", normalizer.std.detach().clone())
        self.projection = nn.Linear(268, 512)
        self.null = nn.Parameter(torch.randn(1, 1, 512) * 0.02)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(512, 8, 2048, dropout=0.1, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(2)
        )

    def forward(self, motion, valid, boundary):
        normalized = ((motion - self.mean) / self.std).masked_fill(~valid[..., None], 0)
        times = torch.arange(WINDOW_FRAMES, device=motion.device)[None] - 3 * boundary[:, None]
        frequencies = torch.exp(torch.arange(0, 512, 2, device=motion.device) * (-math.log(10000) / 512))
        angle = times[..., None] * frequencies
        position = torch.stack((angle.sin(), angle.cos()), -1).flatten(-2)
        tokens = torch.cat((self.null.expand(len(motion), -1, -1), self.projection(normalized) + position), 1)
        good = torch.cat((torch.ones_like(valid[:, :1]), valid), 1)
        blocked, cross = actor_attention_masks(boundary)
        for layer in self.layers:
            tokens = layer(tokens, src_mask=blocked.repeat_interleave(8, 0), src_key_padding_mask=~good)
        return tokens.masked_fill(~good[..., None], 0), good, cross


class ActorAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qnorm = nn.LayerNorm(512)
        self.knorm = nn.LayerNorm(512)
        self.attn = nn.MultiheadAttention(512, 8)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, motion, context, future_valid):
        tokens, valid, blocked = context
        memory = self.knorm(tokens).transpose(0, 1)
        residual = self.attn(self.qnorm(motion), memory, memory,
                             attn_mask=blocked.repeat_interleave(8, 0),
                             key_padding_mask=~valid, need_weights=False)[0]
        return motion + residual.masked_fill(~future_valid.T[..., None], 0)


class Reactor(nn.Module):
    """Add actor observation memory through residual attention at each DFoT block."""

    def __init__(self, base, normalizer, rank):
        super().__init__()
        self.base = base
        install_lora(self.base, rank)
        self.actor_encoder = ActorEncoder(normalizer)
        self.actor_layers = nn.ModuleList(ActorAttention() for _ in range(13))
        decoder = self.base.decoder
        layers = [*decoder.input_blocks, decoder.middle_block, *decoder.output_blocks]
        self.context = None
        for index, layer in enumerate(layers):
            layer.register_forward_hook(self._actor_branch(index))

    def _actor_branch(self, index):
        def apply(_module, _inputs, hidden):
            return self.actor_layers[index](hidden, *self.context)
        return apply

    def prepare_inference_context(self, context, boundary):
        return {"actor_memory": self.actor_encoder(context["actor"], context["actor_valid"], boundary)}

    def forward(self, noisy, levels, history, text, history_levels, history_valid,
                future_valid, boundary, command, context):
        actor = context.get("actor_memory")
        if actor is None:
            actor = self.actor_encoder(context["actor"], context["actor_valid"], boundary)
        self.context = actor, future_valid
        try:
            return self.base(noisy, levels, history, text, history_levels, history_valid,
                             future_valid, boundary, command)
        finally:
            self.context = None
