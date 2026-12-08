"""Shared diffusion coefficients and token-wise deterministic DDIM."""
import torch
from diffusers import DDIMScheduler
from torch import nn

from fms.config import FUTURE_TOKENS


def inference_noise(template, seed=None):
    """Draw separate Gaussian noise for one future proposal and its history."""
    if seed is None:
        return torch.randn_like(template), torch.randn_like(template)
    generator = torch.Generator(device=template.device).manual_seed(seed)
    options = dict(device=template.device, dtype=template.dtype, generator=generator)
    history = torch.randn(template.shape, **options)
    # Use separate deterministic seeds for CUDA history and future noise.
    if template.is_cuda:
        generator.manual_seed(seed + 2**32)
    return torch.randn(template.shape, **options), history


class TokenwiseDDIM(nn.Module):
    def __init__(self):
        super().__init__()
        # Use the shared scaled-linear beta table for training and inference.
        scheduler = DDIMScheduler(
            num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
            beta_schedule="scaled_linear", clip_sample=False,
        )
        self.register_buffer("alpha_bar", scheduler.alphas_cumprod)

    def coefficients(self, levels):
        # For the clean level -1, alpha_bar = 1. Level 0 still adds noise.
        alpha = self.alpha_bar[levels.clamp_min(0)]
        alpha = torch.where(levels < 0, 1, alpha)
        return alpha.sqrt()[..., None], (1 - alpha).sqrt()[..., None]

    def corrupt(self, clean, noise, levels):
        """Compute n_i = sqrt(alpha_bar[t_i]) z_i + sqrt(1 - alpha_bar[t_i]) eps_i."""
        signal, scale = self.coefficients(levels)
        return signal * clean + scale * noise

    def clean(self, noisy, prediction, levels):
        """Estimate z_i = (n_i - sqrt(1 - alpha_bar[t_i]) eps_hat_i) / sqrt(alpha_bar[t_i])."""
        signal, scale = self.coefficients(levels)
        return (noisy - scale * prediction) / signal

    def ddim_step(self, noisy, prediction, levels, next_levels):
        """Recover z_i and reapply the predicted noise at each token's next level (eta = 0)."""
        return self.corrupt(self.clean(noisy, prediction, levels), prediction, next_levels)


def sampling_levels(settings, carried_tokens, device):
    """Return noise levels with shape [rounds + 1, future tokens].

    Retained tokens start at noise levels that increase with distance into the future.
    New tokens start at the highest level. The final row is clean.
    """
    ladder = torch.tensor(settings["levels"], device=device)
    rounds = len(ladder)
    token = torch.arange(FUTURE_TOKENS, device=device)
    carried = token < carried_tokens
    if settings["future"] == "interpolated":
        bins = settings["bins"]
        distance = ((token + 1) * bins + FUTURE_TOKENS - 1) // FUTURE_TOKENS - 1
        floor = settings["future_floor"]
        start = floor + (ladder[-1] - floor) * distance / (bins - 1)
        start = torch.where(carried, start, ladder[-1])
        weight = torch.linspace(1, 0, rounds, device=device)[:, None]
        levels = (ladder[0] + weight * (start - ladder[0])).round().long()
    else:
        floor = torch.searchsorted(ladder, settings["future_floor"]).clamp_max(rounds - 1)
        start = (((token + 1) * rounds + FUTURE_TOKENS - 1) // FUTURE_TOKENS - 1).clamp_min(floor)
        stage = torch.where(carried, start, rounds - 1)
        stages = (stage[None] - torch.arange(rounds, device=device)[:, None]).clamp_min(0)
        levels = ladder[stages]
    return torch.cat((levels, torch.full_like(levels[:1], -1)))
