"""Explicit causal masks for configured frame/latent motion codecs.

All public masks use ``True == allowed``.  Conversion to PyTorch's
``True == blocked`` attention convention happens only at the model boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor


@dataclass(frozen=True)
class MotionEncoderMask:
    """Joint self-attention mask for posterior queries and motion frames."""

    allow: Tensor
    num_frames: int
    num_latents: int
    frames_per_latent: int

    @property
    def blocked(self) -> Tensor:
        return ~self.allow


@dataclass(frozen=True)
class MotionDecoderMasks:
    """Causal motion-query self attention and block-causal latent attention."""

    motion_self_allow: Tensor
    motion_to_latent_allow: Tensor
    frames_per_latent: int

    @property
    def motion_self_blocked(self) -> Tensor:
        return ~self.motion_self_allow

    @property
    def motion_to_latent_blocked(self) -> Tensor:
        return ~self.motion_to_latent_allow


def _validate_shape_contract(num_frames: int, num_latents: int) -> int:
    if num_frames <= 0 or num_latents <= 0:
        raise ValueError("num_frames and num_latents must be positive")
    if num_frames % num_latents != 0:
        raise ValueError("num_frames must be divisible by num_latents")
    return num_frames // num_latents


def build_motion_encoder_mask(
    num_frames: int,
    num_latents: int,
    *,
    device: Optional[torch.device] = None,
) -> MotionEncoderMask:
    """Build the block-causal encoder mask for [mu, logvar, motion].

    With s = T / L frames per latent, posterior query i reads posterior keys
    j <= i and frames t < (i + 1) * s. Motion query t reads frames u <= t
    and posterior keys j with j * s <= t.
    """

    stride = _validate_shape_contract(num_frames, num_latents)
    total = 2 * num_latents + num_frames
    allow = torch.zeros((total, total), dtype=torch.bool, device=device)

    # All four posterior-query quadrants share latent-index causality.
    latent_causal = torch.tril(
        torch.ones((num_latents, num_latents), dtype=torch.bool, device=device)
    )
    allow[:num_latents, :num_latents] = latent_causal
    allow[:num_latents, num_latents : 2 * num_latents] = latent_causal
    allow[num_latents : 2 * num_latents, :num_latents] = latent_causal
    allow[
        num_latents : 2 * num_latents,
        num_latents : 2 * num_latents,
    ] = latent_causal

    # Posterior j observes exactly frames [0, (j+1)*stride).
    motion_offset = 2 * num_latents
    for latent_index in range(num_latents):
        end = (latent_index + 1) * stride
        allow[latent_index, motion_offset : motion_offset + end] = True
        allow[
            num_latents + latent_index,
            motion_offset : motion_offset + end,
        ] = True

    # Motion tokens are causal and may read a latent once that block starts.
    allow[motion_offset:, motion_offset:] = torch.tril(
        torch.ones((num_frames, num_frames), dtype=torch.bool, device=device)
    )
    for frame_index in range(num_frames):
        visible_latents = frame_index // stride + 1
        allow[
            motion_offset + frame_index,
            :visible_latents,
        ] = True
        allow[
            motion_offset + frame_index,
            num_latents : num_latents + visible_latents,
        ] = True

    return MotionEncoderMask(
        allow=allow,
        num_frames=num_frames,
        num_latents=num_latents,
        frames_per_latent=stride,
    )


def build_motion_decoder_masks(
    num_frames: int,
    num_latents: int,
    *,
    device: Optional[torch.device] = None,
) -> MotionDecoderMasks:
    """Allow frame query t to read frames u <= t and latents i <= t // s, with stride s."""

    stride = _validate_shape_contract(num_frames, num_latents)
    motion_self = torch.tril(
        torch.ones((num_frames, num_frames), dtype=torch.bool, device=device)
    )
    motion_to_latent = torch.zeros(
        (num_frames, num_latents), dtype=torch.bool, device=device
    )
    for frame_index in range(num_frames):
        motion_to_latent[frame_index, : frame_index // stride + 1] = True
    return MotionDecoderMasks(
        motion_self_allow=motion_self,
        motion_to_latent_allow=motion_to_latent,
        frames_per_latent=stride,
    )


def validate_frame_valid(
    frame_valid: Optional[Tensor],
    *,
    batch: int,
    num_frames: int,
    device: torch.device,
) -> Tensor:
    """Return a strict, prefix-contiguous ``[B,T]`` validity mask."""

    if frame_valid is None:
        return torch.ones((batch, num_frames), dtype=torch.bool, device=device)
    if tuple(frame_valid.shape) != (batch, num_frames):
        raise ValueError(
            f"frame_valid must have shape {(batch, num_frames)}, got "
            f"{tuple(frame_valid.shape)}"
        )
    if frame_valid.dtype is not torch.bool:
        raise ValueError("frame_valid must be boolean")
    frame_valid = frame_valid.to(device=device)
    if not bool(frame_valid.any(dim=1).all()):
        raise ValueError("every sequence must contain at least one valid frame")
    # Once padding begins, validity may not resume.
    resumed = (~frame_valid[:, :-1]) & frame_valid[:, 1:]
    if bool(resumed.any()):
        raise ValueError("frame_valid must be prefix-contiguous")
    return frame_valid


def latent_valid_from_frames(frame_valid: Tensor, num_latents: int) -> Tensor:
    """Map prefix-valid frames onto their fixed non-overlapping latent blocks."""

    if frame_valid.ndim != 2 or frame_valid.dtype is not torch.bool:
        raise ValueError("frame_valid must be a boolean [B,T] tensor")
    batch, num_frames = frame_valid.shape
    stride = _validate_shape_contract(num_frames, num_latents)
    return frame_valid.reshape(batch, num_latents, stride).any(dim=-1)


def encoder_padding_mask(
    frame_valid: Tensor, num_latents: int
) -> Tuple[Tensor, Tensor]:
    """Return PyTorch key-padding mask and derived latent validity."""

    latent_valid = latent_valid_from_frames(frame_valid, num_latents)
    token_valid = torch.cat((latent_valid, latent_valid, frame_valid), dim=1)
    return ~token_valid, latent_valid
