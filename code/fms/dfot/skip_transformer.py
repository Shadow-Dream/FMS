"""Symmetric skip Transformer blocks for future motion denoising."""
import math
from collections import OrderedDict
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class TimeEmbedding(nn.Sequential):
    def __init__(self, width):
        super().__init__(OrderedDict((
            ("linear_1", nn.Linear(768, width)),
            ("act", nn.SiLU()),
            ("linear_2", nn.Linear(width, width)),
        )))

    def forward(self, levels, dtype):
        frequency = torch.exp(-math.log(10000) * torch.arange(384, device=levels.device) / 384)
        phase = levels.clamp_min(0).reshape(-1, 1).float() * frequency
        features = torch.cat((phase.cos(), phase.sin()), -1).to(dtype)
        return super().forward(features).reshape(*levels.shape, -1)


class LearnedPositions(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pe = nn.Parameter(torch.empty(500, 1, width))
        nn.init.uniform_(self.pe)


class MotionBlock(nn.Module):
    def __init__(self, width, heads, feedforward):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, heads, dropout=0.1)
        self.multihead_attn = nn.MultiheadAttention(width, heads, dropout=0.1)
        self.linear1 = nn.Linear(width, feedforward)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        self.linear2 = nn.Linear(feedforward, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.norm3 = nn.LayerNorm(width)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.dropout3 = nn.Dropout(0.1)

    def prepare_memory(self, memory, padding):
        attention = self.multihead_attn
        rows, batch, width = memory.shape
        heads, depth = attention.num_heads, attention.head_dim
        packed = F.linear(memory, attention.in_proj_weight[width:], attention.in_proj_bias[width:])
        packed = packed.unflatten(-1, (2, width)).permute(2, 0, 1, 3).contiguous()
        keys, values = (item.view(rows, batch * heads, depth).transpose(0, 1) for item in packed.unbind(0))
        bias = (memory.new_zeros(padding.shape).masked_fill(padding, -torch.inf)
                if padding.dtype == torch.bool else padding.to(memory.dtype))
        bias = bias[:, None, None, :].expand(-1, heads, -1, -1).reshape(batch * heads, 1, rows)
        return keys, values, bias

    def _attend_memory(self, motion, prepared):
        attention = self.multihead_attn
        rows, batch, width = motion.shape
        heads, depth = attention.num_heads, attention.head_dim
        keys, values, bias = prepared
        query = F.linear(motion, attention.in_proj_weight[:width], attention.in_proj_bias[:width])
        query = query.view(rows, batch * heads, depth).transpose(0, 1)
        scores = torch.baddbmm(bias, query * math.sqrt(1.0 / depth), keys.transpose(-2, -1))
        attended = torch.bmm(scores.softmax(-1), values)
        output = attention.out_proj(attended.transpose(0, 1).contiguous().view(rows * batch, width))
        return output.view(rows, batch, width)

    def forward(self, motion, memory, *, causal, future_padding, memory_padding, projected=None, memory_mask=None):
        residual = self.self_attn(motion, motion, motion, attn_mask=causal,
                                  key_padding_mask=future_padding)[0]
        motion = self.norm1(motion + self.dropout1(residual))
        if projected is None:
            residual = self.multihead_attn(motion, memory, memory, key_padding_mask=memory_padding,
                                           attn_mask=memory_mask)[0]
        else:
            residual = self._attend_memory(motion, projected)
        motion = self.norm2(motion + self.dropout2(residual))
        residual = self.linear2(self.dropout(self.activation(self.linear1(motion))))
        return self.norm3(motion + self.dropout3(residual))


class SkipDecoder(nn.Module):
    def __init__(self, width, heads, depth, feedforward):
        super().__init__()
        block = MotionBlock(width, heads, feedforward)
        pairs = (depth - 1) // 2
        self.input_blocks = nn.ModuleList(deepcopy(block) for _ in range(pairs))
        self.middle_block = deepcopy(block)
        self.output_blocks = nn.ModuleList(deepcopy(block) for _ in range(pairs))
        self.linear_blocks = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(pairs))
        self.norm = nn.LayerNorm(width)
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def prepare_memory(self, memory, padding, *, early_padding=None, late_padding=None):
        early_padding = padding if early_padding is None else early_padding
        late_padding = padding if late_padding is None else late_padding
        early = tuple(block.prepare_memory(memory, early_padding) for block in self.input_blocks)
        late = tuple(block.prepare_memory(memory, late_padding) for block in (self.middle_block, *self.output_blocks))
        return early + late

    def forward(self, motion, memory, *, causal, future_padding, memory_padding, projected=None,
                early_memory_padding=None, late_memory_padding=None, memory_mask=None,
                early_memory_mask=None, late_memory_mask=None):
        projected = iter(projected if projected is not None else (None,) * (2 * len(self.input_blocks) + 1))
        early_mask = memory_mask if early_memory_mask is None else early_memory_mask
        late_mask = memory_mask if late_memory_mask is None else late_memory_mask
        early_padding = None if early_mask is not None and early_mask.is_floating_point() else (
            memory_padding if early_memory_padding is None else early_memory_padding)
        late_padding = None if late_mask is not None and late_mask.is_floating_point() else (
            memory_padding if late_memory_padding is None else late_memory_padding)
        history = []
        for block in self.input_blocks:
            motion = block(motion, memory, causal=causal, future_padding=future_padding,
                           memory_padding=early_padding, projected=next(projected), memory_mask=early_mask)
            history.append(motion)
        motion = self.middle_block(motion, memory, causal=causal, future_padding=future_padding,
                                   memory_padding=late_padding, projected=next(projected), memory_mask=late_mask)
        for block, projection, skips in zip(self.output_blocks, self.linear_blocks, reversed(history)):
            motion = block(projection(torch.cat((motion, skips), -1)), memory, causal=causal,
                           future_padding=future_padding, memory_padding=late_padding,
                           projected=next(projected), memory_mask=late_mask)
        return self.norm(motion)
