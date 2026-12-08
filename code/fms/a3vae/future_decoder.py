"""Causal decoder context for repeated optimization of one fixed future."""

import torch
from torch.nn import functional as F


class CausalFutureDecoder:
    def __init__(self, codec, history_frames, output_channels, *, future_frames=None):
        self.codec = codec
        self.history_frames = history_frames
        self.frame_end = codec.config.num_frames if future_frames is None else history_frames + future_frames
        if not 0 <= history_frames < self.frame_end <= codec.config.num_frames:
            raise ValueError("The history and future must fit within the decoder window")
        self.history_tokens = history_frames * codec.config.num_latents // codec.config.num_frames
        token_end = (self.frame_end * codec.config.num_latents + codec.config.num_frames - 1) // codec.config.num_frames
        self.prefix_blocks = len(codec.decoder.input_blocks)
        self.layers = (*codec.decoder.input_blocks, codec.decoder.middle_block, *codec.decoder.output_blocks)
        self.output_channels = output_channels
        self.self_blocked = codec.decoder_self_blocked
        self.cross_blocked = codec.decoder_cross_blocked
        assert all(layer.self_attn.batch_first and not layer.norm_first for layer in self.layers)
        if not bool(self.self_blocked[:history_frames, history_frames:].all()
                    & self.cross_blocked[:history_frames, self.history_tokens:].all()):
            raise ValueError("The optimization prefix must be independent of the future latents.")
        future = slice(history_frames, self.frame_end)
        self.self_mask = self._attention_bias(self.self_blocked[future, :self.frame_end])
        self.cross_mask = self._attention_bias(self.cross_blocked[future, :token_end])

    def _attention_bias(self, blocked):
        return self.codec.decoder_position.new_zeros(blocked.shape).masked_fill(blocked, float("-inf"))

    def _skip(self, index, hidden, skips):
        projection = self.codec.decoder.skip_projections[index - self.prefix_blocks - 1]
        return projection(torch.cat((hidden, skips.pop()), dim=-1))

    @torch.no_grad()
    def prepare(self, prefix):
        memory = self.codec.latent_projection(prefix)
        target = self.codec.decoder_position[:self.history_frames][None].expand(len(prefix), -1, -1)
        if not self.history_frames:
            return memory, [(target, target)] * len(self.layers)
        self_mask = self.self_blocked[:self.history_frames, :self.history_frames]
        cross_mask = self.cross_blocked[:self.history_frames, :self.history_tokens]
        cached, skips = [], []
        for index, layer in enumerate(self.layers):
            if index > self.prefix_blocks:
                target = self._skip(index, target, skips)
            attention = layer.self_attn
            width = target.shape[-1]
            keys, values = F.linear(target, attention.in_proj_weight[width:],
                                   attention.in_proj_bias[width:]).chunk(2, dim=-1)
            cached.append((keys, values))
            if index + 1 < len(self.layers):
                target = layer(target, memory, tgt_mask=self_mask, memory_mask=cross_mask)
            if index < self.prefix_blocks:
                skips.append(target)
        return memory, cached

    @staticmethod
    def _attention(module, query, keys, values, mask):
        batch, rows, width = query.shape
        heads = module.num_heads
        depth = width // heads
        query = query.reshape(batch, -1, heads, depth).transpose(1, 2)
        keys = keys.reshape(batch, -1, heads, depth).transpose(1, 2)
        values = values.reshape(batch, -1, heads, depth).transpose(1, 2)
        result = F.scaled_dot_product_attention(query, keys, values, attn_mask=mask)
        result = result.transpose(1, 2).reshape(batch, rows, width)
        return module.out_proj(result)

    def __call__(self, future, history_context):
        prefix_memory, prefix_states = history_context
        memory = torch.cat((prefix_memory, self.codec.latent_projection(future)), dim=1)
        target = self.codec.decoder_position[self.history_frames:self.frame_end][None].expand(len(future), -1, -1)
        skips = []
        for index, (layer, (prefix_k, prefix_v)) in enumerate(zip(self.layers, prefix_states)):
            if index > self.prefix_blocks:
                target = self._skip(index, target, skips)
            attention = layer.self_attn
            query, keys, values = F.linear(target, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)
            keys, values = torch.cat((prefix_k, keys), dim=1), torch.cat((prefix_v, values), dim=1)
            target = layer.norm1(target + self._attention(attention, query, keys, values, self.self_mask))
            attention = layer.multihead_attn
            width = target.shape[-1]
            query = F.linear(target, attention.in_proj_weight[:width], attention.in_proj_bias[:width])
            keys, values = F.linear(memory, attention.in_proj_weight[width:],
                                    attention.in_proj_bias[width:]).chunk(2, dim=-1)
            target = layer.norm2(target + self._attention(attention, query, keys, values, self.cross_mask))
            target = layer.norm3(target + layer.linear2(layer.activation(layer.linear1(target))))
            if index < self.prefix_blocks:
                skips.append(target)
        head = self.codec.motion_head
        channels = self.output_channels
        normalized = F.linear(self.codec.decoder.norm(target), head.weight[:channels], head.bias[:channels])
        norm = self.codec.normalizer
        return normalized.float() * norm.std[:channels] + norm.mean[:channels]
