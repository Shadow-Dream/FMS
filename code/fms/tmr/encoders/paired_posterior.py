"""Variational text–motion encoders for paired interactions."""

import torch
from torch import nn

from fms.text_encoders import load_distilbert

from ..layers import SinusoidalPositions, transformer, with_token_mask


class PairPosteriorEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.projection = nn.Linear(input_dim, 256)
        self.tokens = nn.Parameter(torch.randn(2, 256))
        self.sequence_pos_encoding = SinusoidalPositions(256, batch_first=True, persistent=False)
        self.seqTransEncoder = transformer(256, 4, 1024, 6)

    def forward(self, values, valid):
        return self.parameters_of(values, valid)[0]

    def parameters_of(self, values, valid):
        tokens = self.tokens[None].expand(len(values), -1, -1)
        sequence = torch.cat((tokens, self.projection(values)), 1)
        encoded = self.seqTransEncoder(
            self.sequence_pos_encoding(sequence), src_key_padding_mask=~with_token_mask(valid, 2),
        )
        return encoded[:, 0], encoded[:, 1]


class PairPosteriorTMR(nn.Module):
    """Posterior-mean motion and contextual-text features."""

    def __init__(self, state=None, *, statistics=None, motion_only=False):
        super().__init__()
        self.motion_encoder = PairPosteriorEncoder(264)
        if statistics is None:
            statistics = state["motion_mean"], state["motion_std"]
        self.register_buffer("motion_mean", statistics[0])
        self.register_buffer("motion_std", statistics[1])
        encoders = ["motion_encoder"]
        if not motion_only:
            self.tokenizer, self.context_encoder = load_distilbert()
            self.context_encoder.eval().requires_grad_(False)
            self.text_encoder = PairPosteriorEncoder(768)
            encoders.append("text_encoder")
        if state is not None:
            for name in encoders:
                prefix = name + "."
                getattr(self, name).load_state_dict({
                    key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)
                })

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "context_encoder"):
            self.context_encoder.eval()
        return self

    def normalize_motion(self, values, valid):
        return ((values - self.motion_mean) / self.motion_std).masked_fill(~valid[..., None], 0)

    def posteriors(self, normalized_motion, valid, captions):
        return self.motion_encoder.parameters_of(normalized_motion, valid), self._caption_posterior(captions)

    def motion(self, values, valid):
        return self.motion_encoder(self.normalize_motion(values, valid), valid)

    def text(self, captions):
        return self._caption_posterior(captions)[0]

    def _caption_posterior(self, captions):
        tokens = self.tokenizer(captions, return_tensors="pt", padding=True).to(self.motion_mean.device)
        with torch.no_grad(), torch.autocast(self.motion_mean.device.type, enabled=False):
            features = self.context_encoder(**tokens).last_hidden_state
        # The frozen text head consumes contextual features stored at half precision.
        return self.text_encoder.parameters_of(features.to(torch.float16).float(), tokens.attention_mask.bool())

    def evaluator_state(self):
        return {key: value for key, value in self.state_dict().items() if not key.startswith("context_encoder.")}
