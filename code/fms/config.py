"""Configuration shared by preprocessing, training, generation, and evaluation."""
import json
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = Path(__file__).resolve().with_name("configs")
if not CONFIGS.is_dir():
    CONFIGS = ROOT / "configs"
WEIGHTS = ROOT.parent / "ckpt"

FPS = 30
FRAME_DIM = 268
TOKEN_FRAMES = 3
HISTORY_TOKENS = 10
FUTURE_TOKENS = 20
WINDOW_FRAMES = (HISTORY_TOKENS + FUTURE_TOKENS) * TOKEN_FRAMES
FUTURE_FRAMES = FUTURE_TOKENS * TOKEN_FRAMES
LATENT_DIM = 64

# Shared Controllable DFoT backbone used by every checkpoint.
DFOT_ARCHITECTURE = {"hidden": 512, "ff": 2048, "layers": 13, "heads": 8}


def load_config(path, *, evaluator=False):
    candidate = Path(path)
    if not candidate.is_file():
        name = str(path)
        if not name.endswith(".json"):
            name = name + ".json"
        candidate = CONFIGS / ("tmr" / Path(name) if evaluator else Path(name))
    with candidate.open(encoding="utf-8") as source:
        return json.load(source)


@cache
def text_encoder_settings():
    return load_config(CONFIGS / "text_encoders.json")
