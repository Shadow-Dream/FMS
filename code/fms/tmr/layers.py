"""Transformer layers and sequence masks shared by retrieval models."""

import math

import torch
from torch import nn


def transformer(width, heads, feedforward, depth, *, batch_first=True):
    layer = nn.TransformerEncoderLayer(
        width, heads, feedforward, activation="gelu", batch_first=batch_first,
    )
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class SinusoidalPositions(nn.Module):
    def __init__(self, width, length=5000, *, batch_first=False, persistent=True):
        super().__init__()
        frequency = torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width))
        angle = torch.arange(length)[:, None] * frequency[None]
        table = torch.empty(length, width)
        table[:, 0::2] = angle.sin()
        table[:, 1::2] = angle.cos()
        self.batch_first = batch_first
        self.dropout = nn.Dropout(0.1)
        self.register_buffer("pe", table if batch_first else table[:, None], persistent=persistent)

    def forward(self, values):
        if self.batch_first:
            return self.dropout(values + self.pe[None, :values.shape[1]])
        return self.dropout(values + self.pe[:values.shape[0]])


def with_token_mask(valid, count):
    tokens = valid.new_ones(len(valid), count)
    return torch.cat((tokens, valid), dim=1)
