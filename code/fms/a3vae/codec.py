"""A³VAE encoding and decoding with symmetric Transformer skip connections."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn

from .attention_masks import (
    build_motion_decoder_masks,
    build_motion_encoder_mask,
    encoder_padding_mask,
    latent_valid_from_frames,
    validate_frame_valid,
)
from .config import A3VAEConfig
from .normalization import MotionFeatureNormalizer


@dataclass(frozen=True)
class MotionPosterior:
    mean: Tensor
    logvar: Tensor
    sample: Tensor
    latent_valid: Tensor


@dataclass(frozen=True)
class MotionDecodeOutput:
    normalized: Tensor
    raw: Tensor
    frame_valid: Tensor


@dataclass(frozen=True)
class MotionVAEOutput:
    posterior: MotionPosterior
    reconstruction: MotionDecodeOutput


def _reset_matrix_parameters(module: nn.Module) -> None:
    for parameter in module.parameters():
        if parameter.ndim > 1:
            nn.init.xavier_uniform_(parameter)


class _SkipTransformerEncoder(nn.Module):
    """Odd-depth encoder with symmetric skip connections."""

    def __init__(self, layer: nn.Module, num_layers: int, hidden_dim: int) -> None:
        super().__init__()
        blocks = (num_layers - 1) // 2
        self.input_blocks = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(blocks)]
        )
        self.middle_block = copy.deepcopy(layer)
        self.output_blocks = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(blocks)]
        )
        self.skip_projections = nn.ModuleList(
            [nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(blocks)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        _reset_matrix_parameters(self)

    def forward(
        self,
        x: Tensor,
        *,
        attention_blocked: Optional[Tensor],
        padding_blocked: Tensor,
    ) -> Tensor:
        skips = []
        for layer in self.input_blocks:
            x = layer(
                x,
                src_mask=attention_blocked,
                src_key_padding_mask=padding_blocked,
            )
            skips.append(x)
        x = self.middle_block(
            x,
            src_mask=attention_blocked,
            src_key_padding_mask=padding_blocked,
        )
        for layer, projection in zip(self.output_blocks, self.skip_projections):
            x = projection(torch.cat((x, skips.pop()), dim=-1))
            x = layer(
                x,
                src_mask=attention_blocked,
                src_key_padding_mask=padding_blocked,
            )
        return self.norm(x)


class _SkipTransformerDecoder(nn.Module):
    """Frame-query decoder with symmetric skip connections."""

    def __init__(self, layer: nn.Module, num_layers: int, hidden_dim: int) -> None:
        super().__init__()
        blocks = (num_layers - 1) // 2
        self.input_blocks = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(blocks)]
        )
        self.middle_block = copy.deepcopy(layer)
        self.output_blocks = nn.ModuleList(
            [copy.deepcopy(layer) for _ in range(blocks)]
        )
        self.skip_projections = nn.ModuleList(
            [nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(blocks)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        _reset_matrix_parameters(self)

    @staticmethod
    def _apply_decoder_layer(
        layer: nn.Module,
        target: Tensor,
        memory: Tensor,
        self_blocked: Optional[Tensor],
        cross_blocked: Optional[Tensor],
        target_padding_blocked: Tensor,
        memory_padding_blocked: Tensor,
    ) -> Tensor:
        return layer(
            target,
            memory,
            tgt_mask=self_blocked,
            memory_mask=cross_blocked,
            tgt_key_padding_mask=target_padding_blocked,
            memory_key_padding_mask=memory_padding_blocked,
        )

    def forward(
        self,
        target: Tensor,
        memory: Tensor,
        *,
        self_blocked: Optional[Tensor],
        cross_blocked: Optional[Tensor],
        target_padding_blocked: Tensor,
        memory_padding_blocked: Tensor,
    ) -> Tensor:
        x = target
        skips = []
        for layer in self.input_blocks:
            x = self._apply_decoder_layer(
                layer,
                x,
                memory,
                self_blocked,
                cross_blocked,
                target_padding_blocked,
                memory_padding_blocked,
            )
            skips.append(x)
        x = self._apply_decoder_layer(
            self.middle_block,
            x,
            memory,
            self_blocked,
            cross_blocked,
            target_padding_blocked,
            memory_padding_blocked,
        )
        for layer, projection in zip(self.output_blocks, self.skip_projections):
            x = projection(torch.cat((x, skips.pop()), dim=-1))
            x = self._apply_decoder_layer(
                layer,
                x,
                memory,
                self_blocked,
                cross_blocked,
                target_padding_blocked,
                memory_padding_blocked,
            )
        return self.norm(x)


class A3VAE(nn.Module):
    """Configured ``[B,T,D] -> [B,L,Z] -> [B,T,D]`` pure-motion VAE.

    The Global-268 codec maps a spatially aligned window of 90
    frames at 30 Hz to 30 latent slots of width 64. A latent is valid when
    its three-frame group contains motion. The mask excludes padded frames,
    and the model normalizes features with the fixed training statistics.
    """

    def __init__(
        self,
        config: A3VAEConfig,
        normalizer: MotionFeatureNormalizer,
    ) -> None:
        super().__init__()
        if normalizer.feature_dim != config.motion_dim:
            raise ValueError(
                "normalizer feature dimension disagrees with A3VAEConfig"
            )
        self.config = config
        self.normalizer = normalizer

        self.motion_embedding = nn.Linear(config.motion_dim, config.hidden_dim)
        self.posterior_queries = nn.Parameter(
            torch.empty(2 * config.num_latents, config.hidden_dim)
        )
        self.encoder_position = nn.Parameter(
            torch.empty(config.encoder_sequence_length, config.hidden_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = _SkipTransformerEncoder(
            encoder_layer, config.encoder_layers, config.hidden_dim
        )
        # Project the 2L posterior-query outputs together, then split them
        # into latent means and log variances.
        self.latent_pre = nn.Linear(config.hidden_dim, config.latent_dim)

        self.latent_projection = nn.Linear(config.latent_dim, config.hidden_dim)
        self.decoder_position = nn.Parameter(
            torch.empty(config.num_frames, config.hidden_dim)
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.decoder = _SkipTransformerDecoder(
            decoder_layer, config.decoder_layers, config.hidden_dim
        )
        self.motion_head = nn.Linear(config.hidden_dim, config.motion_dim)

        # Initialize the skip Transformer and projections with Xavier weights.
        nn.init.normal_(self.posterior_queries)
        nn.init.uniform_(self.encoder_position)
        nn.init.uniform_(self.decoder_position)

        encoder_mask = (
            build_motion_encoder_mask(config.num_frames, config.num_latents)
            if config.causal_attention
            else None
        )
        decoder_masks = (
            build_motion_decoder_masks(config.num_frames, config.num_latents)
            if config.causal_attention
            else None
        )
        self.register_buffer(
            "encoder_attention_blocked",
            None if encoder_mask is None else encoder_mask.blocked,
            persistent=False,
        )
        self.register_buffer(
            "decoder_self_blocked",
            None if decoder_masks is None else decoder_masks.motion_self_blocked,
            persistent=False,
        )
        self.register_buffer(
            "decoder_cross_blocked",
            None if decoder_masks is None else decoder_masks.motion_to_latent_blocked,
            persistent=False,
        )

    def _validate_motion(self, motion: Tensor) -> None:
        expected = (self.config.num_frames, self.config.motion_dim)
        if motion.ndim != 3 or tuple(motion.shape[1:]) != expected:
            raise ValueError(
                "motion must have shape [B,%d,%d], got %s"
                % (*expected, tuple(motion.shape))
            )
        if not torch.is_floating_point(motion):
            raise ValueError("motion must be floating point")
        if not bool(torch.isfinite(motion).all()):
            raise ValueError("motion contains non-finite values")

    def encode(
        self,
        motion: Tensor,
        frame_valid: Optional[Tensor] = None,
        *,
        sample_posterior: bool = True,
        noise: Optional[Tensor] = None,
    ) -> MotionPosterior:
        """Encode raw motion into the configured 30x64 posterior."""

        self._validate_motion(motion)
        cfg = self.config
        batch = motion.shape[0]
        valid = validate_frame_valid(
            frame_valid,
            batch=batch,
            num_frames=cfg.num_frames,
            device=motion.device,
        )
        return self._encode_valid(motion, valid, sample_posterior=sample_posterior, noise=noise)

    def _encode_valid(self, motion, valid, *, sample_posterior=False, noise=None):
        cfg = self.config
        batch = motion.shape[0]
        padding_blocked, latent_valid = encoder_padding_mask(valid, cfg.num_latents)
        normalized = self.normalizer.normalize(motion)
        motion_tokens = self.motion_embedding(normalized)
        queries = self.posterior_queries[None].expand(batch, -1, -1)
        sequence = torch.cat((queries, motion_tokens), dim=1)
        sequence = sequence + self.encoder_position[None]
        encoded = self.encoder(
            sequence,
            attention_blocked=self.encoder_attention_blocked,
            padding_blocked=padding_blocked,
        )
        query_output = encoded[:, : 2 * cfg.num_latents]
        statistics = self.latent_pre(query_output)
        mean = statistics[:, : cfg.num_latents]
        logvar = statistics[:, cfg.num_latents :]

        if not sample_posterior:
            if noise is not None:
                raise ValueError("noise cannot be supplied when sample_posterior=False")
            latent = mean
        else:
            if noise is not None:
                if tuple(noise.shape) != tuple(mean.shape):
                    raise ValueError("posterior noise must match [B,L,D_z]")
                if not bool(torch.isfinite(noise).all()):
                    raise ValueError("posterior noise contains non-finite values")
                epsilon = noise.to(device=mean.device, dtype=mean.dtype)
            else:
                epsilon = torch.randn_like(mean)
            # Reparameterize z = mu + exp(logvar / 2) * eps.
            latent = mean + torch.exp(0.5 * logvar) * epsilon

        valid_f = latent_valid.unsqueeze(-1)
        mean = mean.masked_fill(~valid_f, 0.0)
        logvar = logvar.masked_fill(~valid_f, 0.0)
        latent = latent.masked_fill(~valid_f, 0.0)
        return MotionPosterior(
            mean=mean,
            logvar=logvar,
            sample=latent,
            latent_valid=latent_valid,
        )

    def decode(
        self,
        latent: Tensor,
        frame_valid: Optional[Tensor] = None,
        *,
        latent_valid: Optional[Tensor] = None,
    ) -> MotionDecodeOutput:
        """Decode one complete latent sequence with the configured attention."""

        cfg = self.config
        expected_tail = (cfg.num_latents, cfg.latent_dim)
        if latent.ndim != 3 or tuple(latent.shape[1:]) != expected_tail:
            raise ValueError(
                "latent must have shape [B,%d,%d], got %s"
                % (*expected_tail, tuple(latent.shape))
            )
        if not torch.is_floating_point(latent) or not bool(torch.isfinite(latent).all()):
            raise ValueError("latent must be a finite floating-point tensor")
        batch = latent.shape[0]
        valid = validate_frame_valid(
            frame_valid,
            batch=batch,
            num_frames=cfg.num_frames,
            device=latent.device,
        )
        required_latent_valid = latent_valid_from_frames(valid, cfg.num_latents)
        if latent_valid is None:
            latent_valid = required_latent_valid
        else:
            if tuple(latent_valid.shape) != (batch, cfg.num_latents):
                raise ValueError("latent_valid must have shape [B,num_latents]")
            if latent_valid.dtype is not torch.bool:
                raise ValueError("latent_valid must be boolean")
            latent_valid = latent_valid.to(device=latent.device)
            if bool((required_latent_valid & ~latent_valid).any()):
                raise ValueError("latent_valid does not cover every valid frame")

        return self._decode_valid(latent, valid, latent_valid)

    def _decode_valid(self, latent, valid, latent_valid):
        """Decode tensors whose shape and validity masks have already been checked."""
        memory = self.latent_projection(latent)
        target = self.decoder_position[None].expand(len(latent), -1, -1)
        decoded = self.decoder(
            target,
            memory,
            self_blocked=self.decoder_self_blocked,
            cross_blocked=self.decoder_cross_blocked,
            target_padding_blocked=~valid,
            memory_padding_blocked=~latent_valid,
        )
        normalized = self.motion_head(decoded)
        normalized = normalized.masked_fill(~valid.unsqueeze(-1), 0.0)
        # Convert to physical units in
        # FP32 even when the Transformer/head run under BF16 autocast.
        with torch.autocast(device_type=normalized.device.type, enabled=False):
            raw = self.normalizer.denormalize(normalized.float())
        raw = raw.masked_fill(~valid.unsqueeze(-1), 0.0)
        return MotionDecodeOutput(
            normalized=normalized,
            raw=raw,
            frame_valid=valid,
        )

    def forward(
        self,
        motion: Tensor,
        frame_valid: Optional[Tensor] = None,
        *,
        sample_posterior: bool = True,
        noise: Optional[Tensor] = None,
    ) -> MotionVAEOutput:
        posterior = self.encode(
            motion,
            frame_valid,
            sample_posterior=sample_posterior,
            noise=noise,
        )
        reconstruction = self.decode(
            posterior.sample,
            frame_valid,
            latent_valid=posterior.latent_valid,
        )
        return MotionVAEOutput(
            posterior=posterior,
            reconstruction=reconstruction,
        )
