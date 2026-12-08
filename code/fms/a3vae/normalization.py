"""Fixed feature means and scales from the training partition."""
import torch
from torch import nn


class MotionFeatureNormalizer(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32)
        std = torch.as_tensor(std, dtype=torch.float32)
        if mean.ndim != 1 or mean.shape != std.shape or not torch.isfinite(mean).all():
            raise ValueError("Expected matching finite per-feature statistics")
        if not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Feature scales must be finite and positive")
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("std", std.detach().clone())

    @property
    def feature_dim(self):
        return self.mean.numel()

    def normalize(self, motion):
        return (motion - self.mean) / self.std

    def denormalize(self, motion):
        return motion * self.std + self.mean
