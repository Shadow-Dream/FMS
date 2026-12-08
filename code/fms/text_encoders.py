"""Frozen text encoders used by generation and motion retrieval."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from fms.config import text_encoder_settings
from fms.inference_graph import CudaReplay


class SentenceT5TextEncoder:
    """Frozen Sentence-T5 encoder, masked mean pooling, and dense projection."""
    def __init__(self, device):
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer, T5EncoderModel

        settings = text_encoder_settings()["sentence_t5"]
        source = settings["repo_id"]
        self.tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
        self.model = T5EncoderModel.from_pretrained(
            source, use_safetensors=True, torch_dtype=torch.float32,
        )
        self.model.to(device).eval().requires_grad_(False)
        projection = hf_hub_download(source, settings["projection_file"])
        self.projection = load_file(projection)["linear.weight"].float().to(device)
        self.device = device
        self.cache = {}
        self._replay = None
        self._exact_token_limit = 0

    def _embed(self, ids, mask):
        hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        valid = mask[..., None]
        pooled = (hidden * valid).sum(1) / valid.sum(1).clamp_min(1)
        embedding = torch.nn.functional.linear(pooled, self.projection)
        return torch.nn.functional.normalize(embedding, dim=-1)

    @torch.no_grad()
    def enable_cuda_replay(self, *, exact_token_limit=0):
        self._exact_token_limit = exact_token_limit
        lengths = tuple(range(1, exact_token_limit + 1)) if exact_token_limit else (32, 64, 128, 256)
        self._replay = CudaReplay(self._embed, max_variants=len(lengths))
        for length in lengths:
            ids = torch.full((1, length), self.tokenizer.pad_token_id, device=self.device)
            mask = torch.zeros_like(ids)
            ids[0, 0], mask[0, 0] = self.tokenizer.eos_token_id, 1
            self._replay(ids, mask)

    def _single(self, caption):
        tokens = self.tokenizer(caption, return_tensors="pt", truncation=True, max_length=256)
        ids, mask = tokens.input_ids, tokens.attention_mask
        if self._exact_token_limit:
            # Equal token dimensions preserve the FP32 reduction order.
            forward = self._replay if ids.shape[1] <= self._exact_token_limit else self._embed
            return forward(ids.to(self.device), mask.to(self.device))
        length = next(size for size in (32, 64, 128, 256) if size >= ids.shape[1])
        pad = (0, length - ids.shape[1])
        return self._replay(torch.nn.functional.pad(ids, pad, value=self.tokenizer.pad_token_id).to(self.device),
                            torch.nn.functional.pad(mask, pad).to(self.device))

    @torch.no_grad()
    def __call__(self, texts):
        new = list(dict.fromkeys(text for text in texts if text not in self.cache))
        for start in range(0, len(new), 32):
            captions = new[start:start + 32]
            if len(captions) == 1 and self._replay is not None:
                vectors = self._single(captions[0])
            else:
                tokens = self.tokenizer(captions, return_tensors="pt", padding=True,
                                        truncation=True, max_length=256).to(self.device)
                vectors = self._embed(tokens.input_ids, tokens.attention_mask)
            self.cache.update(zip(captions, vectors))
        return torch.stack([self.cache[text] for text in texts])


def load_distilbert():
    """Load the contextual token features consumed by the TMR text heads."""
    from transformers import AutoModel, AutoTokenizer

    settings = text_encoder_settings()["distilbert"].copy()
    source = settings.pop("repo_id")
    tokenizer = AutoTokenizer.from_pretrained(source, **settings)
    model = AutoModel.from_pretrained(source, use_safetensors=True, **settings)
    return tokenizer, model


class OpenAICLIPTokenizer:
    """Use the official OpenAI CLIP text and padding conventions."""

    def __init__(self):
        from clip import tokenize

        self.tokenize = tokenize

    def __call__(self, captions):
        return self.tokenize(list(captions), truncate=True)


def load_clip_embeddings():
    """Load the frozen token and position embeddings from OpenAI CLIP."""
    from clip import load

    model_name = text_encoder_settings()["clip"]["model_name"]
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    model, _ = load(model_name, device="cpu", jit=True, download_root=str(cache))
    state = model.state_dict()
    return {key: state[key] for key in ("token_embedding.weight", "positional_embedding")}
