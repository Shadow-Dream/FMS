import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.activations import GEGLU
from diffusers.models.attention_processor import Attention


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner = int(dim * mult)
        self.proj_in = GEGLU(dim, inner)
        self.proj_out = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(inner, dim))

    def forward(self, x): return self.proj_out(self.proj_in(x))


class RelationBias(nn.Module):
    def __init__(self, n_heads, rel_dim=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, rel_dim), nn.GELU(), nn.Linear(rel_dim, n_heads)
        )

    def forward(self, S, T, device, seq_idx=None, ctrl_idx=None):
        if seq_idx is None:
            seq_idx = torch.arange(S, device=device, dtype=torch.float32)
        if ctrl_idx is None:
            ctrl_idx = torch.arange(T, device=device, dtype=torch.float32)
        rel = seq_idx[:, None] - ctrl_idx[None, :]
        feat = torch.stack([torch.sin(rel/4.0), torch.cos(rel/4.0)], dim=-1)
        return self.mlp(feat).permute(2, 0, 1).unsqueeze(0)  # [1,H,S,T]


class InterAdapterBasicTransformerBlock(nn.Module):
    def __init__(self, dim, num_attention_heads, attention_head_dim, cross_attention_dim,
                 dropout=0.0, rel_bias_dim=48, film=True):
        super().__init__()
        self.dim, self.h, self.dk = dim, num_attention_heads, attention_head_dim
        self.cross_dim = cross_attention_dim
        self.film = film

        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = Attention(query_dim=dim, heads=num_attention_heads,
                                   dim_head=attention_head_dim, dropout=dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, self.h * self.dk)
        self.k_proj = nn.Linear(cross_attention_dim, self.h * self.dk)
        self.v_proj = nn.Linear(cross_attention_dim, self.h * self.dk)
        self.o_proj = nn.Linear(self.h * self.dk, dim)
        self.rel_bias = RelationBias(self.h, rel_dim=rel_bias_dim)
        self.drop = nn.Dropout(dropout)
        self.film_head = nn.Linear(dim, 2 * dim) if film else None

        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, mult=4, dropout=dropout)

        self.alpha_self = nn.Parameter(torch.tensor(1.0))
        self.alpha_cross = nn.Parameter(torch.tensor(1.0))
        self.alpha_ff = nn.Parameter(torch.tensor(1.0))

    def _cross_delta(self, x_norm, enc, enc_mask, seq_idx, ctrl_idx, x_base):
        B, S, D = x_norm.shape
        T = enc.size(1)
        q = self.q_proj(x_norm).view(B, S, self.h, self.dk).transpose(1, 2)
        k = self.k_proj(enc).view(B, T, self.h, self.dk).transpose(1, 2)
        v = self.v_proj(enc).view(B, T, self.h, self.dk).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dk)
        attn = attn + self.rel_bias(S, T, x_norm.device,
                                    seq_idx=seq_idx, ctrl_idx=ctrl_idx)
        if enc_mask is not None:
            if enc_mask.ndim == 2:
                enc_mask = enc_mask[:, None, None, :].to(torch.bool)
            attn = attn.masked_fill(enc_mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(
            1, 2).contiguous().view(B, S, self.h*self.dk)
        cx = self.o_proj(out)
        if self.film:
            gamma, beta = self.film_head(cx).chunk(2, dim=-1)
            mod = (1 + torch.tanh(gamma)) * x_base + torch.tanh(beta)
            delta = mod - x_base
        else:
            delta = cx
        return delta

    def forward(self, hidden_states, encoder_hidden_states,
                attention_mask=None, encoder_attention_mask=None,
                seq_idx=None, ctrl_idx=None):
        x = hidden_states
        s_out = self.self_attn(self.norm1(x), attention_mask=attention_mask)
        x = x + self.alpha_self * s_out

        x_norm = self.norm2(x)
        delta_raw = self._cross_delta(
            x_norm, encoder_hidden_states, encoder_attention_mask, seq_idx, ctrl_idx, x
        )

        x = x + self.alpha_cross * delta_raw

        f_out = self.ff(self.norm3(x))
        x = x + self.alpha_ff * f_out
        return x
