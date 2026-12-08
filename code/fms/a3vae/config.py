"""Architecture and sequence dimensions of the Global-268 A³VAE."""
from dataclasses import dataclass

from fms.config import FRAME_DIM, LATENT_DIM, TOKEN_FRAMES, WINDOW_FRAMES


@dataclass(frozen=True)
class A3VAEConfig:
    motion_dim: int = FRAME_DIM
    num_frames: int = WINDOW_FRAMES
    num_latents: int = WINDOW_FRAMES // TOKEN_FRAMES
    latent_dim: int = LATENT_DIM
    hidden_dim: int = 256
    ff_dim: int = 1024
    num_heads: int = 4
    encoder_layers: int = 9
    decoder_layers: int = 9
    dropout: float = 0.1
    causal_attention: bool = True

    @property
    def frames_per_latent(self):
        return self.num_frames // self.num_latents

    @property
    def encoder_sequence_length(self):
        return 2 * self.num_latents + self.num_frames
