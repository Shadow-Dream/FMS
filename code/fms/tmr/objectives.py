"""Reconstruction, retrieval, and paired-representation alignment losses."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from torch.nn import functional as F

from .layers import SinusoidalPositions


class MotionDecoder(nn.Module):
    """Reconstruct the valid motion frames from one sampled latent."""

    def __init__(self, *, paired):
        super().__init__()
        self.batch_first = paired
        self.sequence_pos_encoding = SinusoidalPositions(256, batch_first=paired)
        layer = nn.TransformerDecoderLayer(256, 4, 1024, activation="gelu", batch_first=paired)
        self.seqTransDecoder = nn.TransformerDecoder(layer, 6 if paired else 4)
        self.final_layer = nn.Linear(256, 264 if paired else 66)

    def forward(self, latent, valid):
        batch, frames = valid.shape
        queries = latent.new_zeros(batch, frames, latent.shape[1])
        memory = latent[:, None]
        if not self.batch_first:
            queries, memory = queries.transpose(0, 1), memory.transpose(0, 1)
        decoded = self.seqTransDecoder(
            self.sequence_pos_encoding(queries), memory, tgt_key_padding_mask=~valid,
        )
        if not self.batch_first:
            decoded = decoded.transpose(0, 1)
        return self.final_layer(decoded).masked_fill(~valid[..., None], 0)


def symmetric_cross_entropy(logits):
    labels = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def variational_loss(model, decoder, motion, valid, captions, sentences, settings):
    target = model.normalize_motion(motion, valid)
    distributions = [
        Normal(mean.float(), (0.5 * log_variance.float()).exp())
        for mean, log_variance in model.posteriors(target, valid, captions)
    ]
    motion_posterior, text_posterior = distributions
    # Each posterior reconstructs the same reference and stays close to the other
    # posterior and to N(0, I). Retrieval uses the two means at evaluation time.
    text_latent, motion_latent = text_posterior.rsample(), motion_posterior.rsample()
    text_reconstruction = decoder(text_latent, valid)
    motion_reconstruction = decoder(motion_latent, valid)
    precision = torch.autocast(motion.device.type, enabled=False) if settings.get("fp32_loss") else nullcontext()
    with precision:
        reconstruction = (
            F.smooth_l1_loss(text_reconstruction.float(), target)
            + F.smooth_l1_loss(motion_reconstruction.float(), target)
        )
        prior = Normal(torch.zeros_like(motion_latent), torch.ones_like(motion_latent))
        kl = (
            kl_divergence(text_posterior, motion_posterior).mean()
            + kl_divergence(motion_posterior, text_posterior).mean()
            + kl_divergence(motion_posterior, prior).mean()
            + kl_divergence(text_posterior, prior).mean()
        )
        latent = F.smooth_l1_loss(motion_latent, text_latent)
        logits = F.normalize(motion_latent, dim=-1) @ F.normalize(text_latent, dim=-1).T
        # Semantically equivalent captions should not become negatives. Keep the
        # matched motion and caption on the diagonal as the positive pair.
        similarity = sentences @ sentences.T
        filtered = similarity > settings["negative_threshold"]
        if "negative_ceiling" in settings:
            filtered &= similarity < settings["negative_ceiling"]
        filtered.fill_diagonal_(False)
        contrastive = symmetric_cross_entropy(logits.masked_fill(filtered, -torch.inf) / settings["temperature"])
        return (
            reconstruction * settings["reconstruction_weight"] + kl * settings["kl_weight"]
            + latent * settings["latent_weight"] + contrastive * settings["contrastive_weight"]
        )


def contrastive_loss(model, motion, valid, captions):
    # Both projections have unit norm before scaling, so their dot product
    # applies the square of the learned scale to the cosine similarity.
    return symmetric_cross_entropy(model.motion(motion, valid) @ model.text(captions).T)


def alignment_loss(model, teacher, motion, reference, valid):
    """Fit both representations to the mean of their frozen teacher embeddings."""
    inputs = torch.cat((motion, reference))
    mask = torch.cat((valid, valid))
    with torch.no_grad():
        first, second = teacher.motion(inputs, mask).chunk(2)
        target = (first + second) * 0.5
    return F.mse_loss(model.motion(inputs, mask), torch.cat((target, target)))
