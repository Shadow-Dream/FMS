"""The unscaled low-rank transfers used by the VAE and denoiser."""
import math

from torch import nn
from torch.nn.utils import parametrize


class LowRank(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        self.a = nn.Parameter(weight.new_empty(rank, weight.shape[1]))
        self.b = nn.Parameter(weight.new_zeros(weight.shape[0], rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, weight):
        # Keep W frozen and learn the unscaled low-rank update BA.
        return weight + self.b @ self.a


def install_lora(model, rank, *, component=None):
    model.requires_grad_(False)
    prefixes = {
        "decoder": ("decoder.", "latent_projection.", "motion_head."),
        "encoder": ("encoder.", "motion_embedding.", "latent_pre."),
    }.get(component)
    for name, layer in list(model.named_modules()):
        if prefixes and not name.startswith(prefixes):
            continue
        if not isinstance(layer, (nn.Linear, nn.MultiheadAttention)):
            continue
        for key, weight in list(layer.named_parameters(recurse=False)):
            if key in ("weight", "in_proj_weight") and weight.ndim == 2:
                parametrize.register_parametrization(layer, key, LowRank(weight, rank))


def tensor_state(model, *, merge=False):
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    if merge:
        state = {name: value for name, value in state.items() if ".parametrizations." not in name}
        for name, module in model.named_modules():
            if parametrize.is_parametrized(module):
                for key in module.parametrizations:
                    state[f"{name}.{key}"] = getattr(module, key).detach().cpu().clone()
    return {name: value for name, value in state.items() if name != "normalizer.count"}
