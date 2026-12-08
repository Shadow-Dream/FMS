"""Position-only Pos10TMR motion and caption encoders."""

import torch
from torch import nn

from fms.text_encoders import load_distilbert

from ..layers import SinusoidalPositions, transformer, with_token_mask


class PosteriorEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mu_token = nn.Parameter(torch.randn(256))
        self.logvar_token = nn.Parameter(torch.randn(256))
        self.sequence_pos_encoding = SinusoidalPositions(256)
        self.seqTransEncoder = transformer(256, 4, 1024, 4, batch_first=False)

    def mean(self, tokens, valid):
        return self.posterior(tokens, valid)[0]

    def posterior(self, tokens, valid):
        # The two learned tokens pool the valid sequence into a diagonal Gaussian.
        posterior_tokens = torch.stack((self.mu_token, self.logvar_token))
        sequence = torch.cat((posterior_tokens[:, None].expand(-1, len(tokens), -1), tokens.transpose(0, 1)))
        encoded = self.seqTransEncoder(
            self.sequence_pos_encoding(sequence), src_key_padding_mask=~with_token_mask(valid, 2),
        )
        return encoded[0], encoded[1]


class PositionEncoder(PosteriorEncoder):
    def __init__(self):
        super().__init__()
        self.skel_embedding = nn.Linear(66, 256)

    def forward(self, values, valid):
        return self.parameters_of(values, valid)[0]

    def parameters_of(self, values, valid):
        return self.posterior(self.skel_embedding(values), valid)


class CaptionEncoder(PosteriorEncoder):
    def __init__(self):
        super().__init__()
        self.tokenizer, self.text_model = load_distilbert()
        self.text_model.eval().requires_grad_(False)
        self.projection = nn.Sequential(nn.ReLU(), nn.Linear(768, 256))

    def forward(self, captions):
        return self.parameters_of(captions)[0]

    def parameters_of(self, captions):
        tokens = self.tokenizer(captions, return_tensors="pt", padding=True).to(self.mu_token.device)
        with torch.no_grad(), torch.autocast(self.mu_token.device.type, enabled=False):
            hidden = self.text_model(**tokens).last_hidden_state
        return self.posterior(self.projection(hidden), tokens.attention_mask.bool())

    def train(self, mode=True):
        super().train(mode)
        self.text_model.eval()
        return self


class PositionTMR(nn.Module):
    def __init__(self, state=None, *, statistics=None, motion_only=False):
        super().__init__()
        self.motionencoder = PositionEncoder()
        if statistics is None:
            statistics = state["normalization.mean"], state["normalization.std"]
        self.register_buffer("motion_mean", statistics[0])
        self.register_buffer("motion_std", statistics[1])
        if state is not None:
            self.motionencoder.load_state_dict({
                key.removeprefix("motionencoder."): value
                for key, value in state.items() if key.startswith("motionencoder.")
            })
        if motion_only:
            return
        self.textencoder = CaptionEncoder()
        if state is not None:
            caption_state = {
                "text_model." + key: value for key, value in self.textencoder.text_model.state_dict().items()
            }
            caption_state.update({
                key.removeprefix("textencoder."): value
                for key, value in state.items() if key.startswith("textencoder.")
            })
            self.textencoder.load_state_dict(caption_state)

    def normalize_motion(self, values, valid):
        return ((values - self.motion_mean) / self.motion_std).masked_fill(~valid[..., None], 0)

    def posteriors(self, normalized_motion, valid, captions):
        return self.motionencoder.parameters_of(normalized_motion, valid), self.textencoder.parameters_of(captions)

    def motion(self, values, valid):
        return self.motionencoder(self.normalize_motion(values, valid), valid)

    def text(self, captions):
        return self.textencoder(captions)

    def evaluator_state(self):
        return {
            **{"motionencoder." + key: value for key, value in self.motionencoder.state_dict().items()},
            **{"textencoder." + key: value for key, value in self.textencoder.state_dict().items()
               if not key.startswith("text_model.")},
            "normalization.mean": self.motion_mean,
            "normalization.std": self.motion_std,
        }
