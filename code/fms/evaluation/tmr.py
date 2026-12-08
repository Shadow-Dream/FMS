"""Frozen text–motion embedding interface used by evaluation."""

from pathlib import Path

import numpy as np
import torch

from fms.checkpoints import evaluator_weights_path
from fms.tmr.encoders import tmr_architecture
from fms.tmr.encoders.position import CaptionEncoder, PositionEncoder, PositionTMR, PosteriorEncoder
from fms.tmr.layers import SinusoidalPositions, transformer, with_token_mask


class FrozenEvaluator:
    """Embed valid 10 Hz sequences and captions with the frozen task evaluator."""

    def __init__(self, profile, device, *, weights=None, motion_only=False):
        from safetensors.torch import load_file

        self.device = torch.device(device)
        self.motion_only = motion_only
        path = Path(weights) if weights is not None else evaluator_weights_path(profile)
        if not path.is_file():
            raise FileNotFoundError(f"This task requires the frozen {profile} TMR weights: {path}")
        architecture = tmr_architecture(profile)
        self.model = architecture(load_file(path), motion_only=motion_only).to(self.device).eval().requires_grad_(False)

    def _motion_batches(self, sequences):
        for start in range(0, len(sequences), 32):
            part = sequences[start:start + 32]
            lengths = torch.tensor([len(sequence) for sequence in part], device=self.device)
            frames = max(len(sequence) for sequence in part)
            values = torch.zeros(len(part), frames, part[0].shape[1], device=self.device)
            for row, sequence in zip(values, part):
                row[:len(sequence)] = torch.as_tensor(sequence, device=self.device)
            valid = torch.arange(frames, device=self.device)[None] < lengths[:, None]
            yield values, valid

    @torch.inference_mode()
    def motion(self, sequences):
        return np.concatenate([
            self.model.motion(values, valid).cpu().numpy()
            for values, valid in self._motion_batches(sequences)
        ])

    @torch.inference_mode()
    def motion_embeddings(self, sequences):
        """Return retrieval and Fréchet features from the same motion encoding."""
        encode = getattr(self.model, "motion_embeddings", None)
        if encode is None:
            embeddings = self.motion(sequences)
            return embeddings, embeddings

        retrieval, frechet = [], []
        for values, valid in self._motion_batches(sequences):
            similarity, projection = encode(values, valid)
            retrieval.append(similarity.cpu().numpy())
            frechet.append(projection.cpu().numpy())
        return np.concatenate(retrieval), np.concatenate(frechet)

    @torch.inference_mode()
    def text(self, captions):
        if self.motion_only:
            raise ValueError("The motion-only evaluator uses frozen text embeddings.")
        return np.concatenate([
            self.model.text(captions[start:start + 32]).cpu().numpy()
            for start in range(0, len(captions), 32)
        ])
