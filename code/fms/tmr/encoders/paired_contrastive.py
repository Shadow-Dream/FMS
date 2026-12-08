"""Contrastive text–motion encoders for paired interactions."""

import torch
from torch import nn
from torch.nn import functional as F

from fms.text_encoders import OpenAICLIPTokenizer, load_clip_embeddings

from ..layers import SinusoidalPositions, transformer, with_token_mask


CLIP_KEYS = ("token_embedding.weight", "positional_embedding")


class PairContrastiveEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_token = nn.Parameter(torch.randn(1, 1024))
        self.embed_motion = nn.Linear(264, 1024)
        self.sequence_pos_encoder = SinusoidalPositions(1024, length=2000, batch_first=True)
        self.transformer = transformer(1024, 8, 2048, 8)
        self.out_ln = nn.LayerNorm(1024)
        self.out = nn.Linear(1024, 512)

    def forward(self, values, valid):
        query = self.query_token[None].expand(len(values), -1, -1)
        sequence = torch.cat((query, self.embed_motion(values)), 1)
        encoded = self.transformer(
            self.sequence_pos_encoder(sequence), src_key_padding_mask=~with_token_mask(valid, 1),
        )
        return self.out(self.out_ln(encoded[:, 0]))


class PairContrastiveTMR(nn.Module):
    """Motion and language projections with the same learned retrieval scale."""

    def __init__(self, state=None, *, motion_only=False):
        super().__init__()
        self.latent_scale = nn.Parameter(torch.ones(1))
        self.motion_encoder = PairContrastiveEncoder()
        if motion_only:
            self.load_state_dict({
                key: value for key, value in state.items()
                if key == "latent_scale" or key.startswith("motion_encoder.")
            })
            return
        self.tokenizer = OpenAICLIPTokenizer()
        frozen = state if state is not None and all(key in state for key in CLIP_KEYS) else load_clip_embeddings()
        self.token_embedding = nn.Embedding.from_pretrained(frozen[CLIP_KEYS[0]].float())
        self.positional_embedding = nn.Parameter(frozen[CLIP_KEYS[1]].float(), requires_grad=False)
        self.textTransEncoder = transformer(768, 8, 2048, 8)
        self.text_ln = nn.LayerNorm(768)
        self.out = nn.Linear(768, 512)
        if state is not None:
            self.load_state_dict({**{key: frozen[key] for key in CLIP_KEYS}, **state})

    def motion_embeddings(self, values, valid):
        # Inter-X generation FID uses the projection of the frozen motion
        # encoder. Retrieval uses its native contrastive scaling.
        projection = self.motion_encoder(values, valid)
        retrieval = F.normalize(projection, dim=-1) * self.latent_scale
        return retrieval, projection

    def motion(self, values, valid):
        return self.motion_embeddings(values, valid)[0]

    def text(self, captions):
        tokens = self.tokenizer(captions).to(self.latent_scale.device)
        encoded = self.textTransEncoder(self.token_embedding(tokens) + self.positional_embedding)
        end = tokens.argmax(dim=-1)
        embedding = self.out(self.text_ln(encoded)[torch.arange(len(tokens), device=tokens.device), end])
        return F.normalize(embedding, dim=-1) * self.latent_scale

    def evaluator_state(self):
        return {key: value for key, value in self.state_dict().items() if key not in CLIP_KEYS}
