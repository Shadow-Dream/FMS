"""CUDA recurrence for the positions used by the TTO objective."""

import torch
import triton
import triton.language as tl


@triton.jit
def _positions(raw, anchor, output, raw_batch: tl.constexpr, raw_time: tl.constexpr,
               anchor_batch: tl.constexpr, frames: tl.constexpr, anchored: tl.constexpr,
               weight: tl.constexpr):
    batch = tl.program_id(0)
    channel = tl.arange(0, 128)
    active = channel < 66
    raw += batch * raw_batch + channel
    output += batch * frames * 66 + channel
    if anchored:
        last = tl.load(anchor + batch * anchor_batch + channel, active, 0)
        start = 0
    else:
        last = tl.load(raw, active, 0)
        tl.store(output, last, active)
        start = 1
    for frame in range(start, frames):
        position = tl.load(raw + frame * raw_time, active, 0)
        displacement = tl.load(raw + frame * raw_time + 66, active, 0)
        last = (1.0 - weight) * position + weight * (last + displacement)
        tl.store(output + frame * 66, last, active)


@triton.jit
def _position_gradient(gradient, raw_gradient, grad_batch: tl.constexpr, grad_time: tl.constexpr,
                       grad_channel: tl.constexpr, channels: tl.constexpr, frames: tl.constexpr,
                       anchored: tl.constexpr, weight: tl.constexpr):
    batch = tl.program_id(0)
    channel = tl.arange(0, 128)
    active = channel < 66
    gradient += batch * grad_batch + channel * grad_channel
    raw_gradient += batch * frames * channels + channel
    carry = tl.full((128,), 0., tl.float32)
    for reverse_index in range(0, frames):
        frame = frames - reverse_index - 1
        incoming = tl.load(gradient + frame * grad_time, active, 0).to(tl.float32) + carry
        if not anchored and frame == 0:
            tl.store(raw_gradient, incoming, active)
        else:
            carry = weight * incoming
            tl.store(raw_gradient + frame * channels, (1.0 - weight) * incoming, active)
            tl.store(raw_gradient + frame * channels + 66, carry, active)


class _FusedPositions(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, history, weight):
        batch, frames, channels = raw.shape
        anchored = history.shape[1] > 0
        anchor = history[:, -1] if anchored else raw[:, 0]
        result = raw.new_empty((batch, frames, 66))
        _positions[(batch,)](raw, anchor, result, *raw.stride()[:2], anchor.stride(0),
                            frames, anchored, weight, num_warps=4, enable_fp_fusion=False)
        ctx.raw_shape = raw.shape
        ctx.anchored = anchored
        ctx.weight = weight
        return result

    @staticmethod
    def backward(ctx, gradient):
        batch, frames, channels = ctx.raw_shape
        raw = gradient.new_zeros(ctx.raw_shape)
        _position_gradient[(batch,)](gradient, raw, *gradient.stride(), channels, frames,
                                    ctx.anchored, ctx.weight, num_warps=4, enable_fp_fusion=False)
        return raw, None, None


def fuse_positions(raw, history, weight):
    """Keep the sequential FP32 arithmetic while differentiating only future poses."""
    return _FusedPositions.apply(raw.contiguous(), history.contiguous(), weight)
