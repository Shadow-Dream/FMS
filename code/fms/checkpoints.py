"""Model construction and portable tensor loading."""
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from fms.a3vae import A3VAE, A3VAEConfig
from fms.a3vae.normalization import MotionFeatureNormalizer
from fms.adaptation.reactor import Reactor
from fms.config import WEIGHTS
from fms.dfot.denoiser import ControllableDFoT


def _structured_weight(base, name):
    """Map logical weight names to ckpt/<dataset>/<role>.safetensors."""
    for suffix, role in (("_vae", "vae"), ("_base", "base"), ("_pose", "pose")):
        if name.endswith(suffix):
            dataset = name[:-len(suffix)]
            return base / dataset / f"{role}.safetensors"
    return base / name / "generator.safetensors"


def weights_path(name):
    for root in (WEIGHTS, Path("ckpt")):
        structured = _structured_weight(root, name)
        if structured.is_file():
            return structured
        flat = root / "motion" / f"{name}.safetensors"
        if flat.is_file():
            return flat
    return _structured_weight(WEIGHTS, name)


def evaluator_weights_path(profile):
    filename = "pos10tmr.safetensors" if profile == "hml" else "tmr.safetensors"
    for root in (WEIGHTS, Path("ckpt")):
        structured = root / profile / filename
        if structured.is_file():
            return structured
        flat = root / "tmr" / f"{profile}.safetensors"
        if flat.is_file():
            return flat
    return WEIGHTS / profile / filename


def read_tensors(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model tensors needed for {path}")
    state = load_file(path, device="cpu")
    if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Expected a dictionary of model tensors")
    return state


def make_codec(config, device, *, path=None, initialize=True, statistics=None):
    dataset = config["dataset"]
    name = "hml" if config["condition"] == "timing" else dataset
    state = read_tensors(path or weights_path(name + "_vae")) if initialize or statistics is None else {}
    if statistics is None:
        statistics = state["normalizer.mean"], state["normalizer.std"]
    model = A3VAE(A3VAEConfig(), MotionFeatureNormalizer(*statistics))
    if initialize:
        model.load_state_dict(state)
    return model.to(device)


def make_denoiser(config, normalizer, device, *, path=None, pretrained=True, initialize=True):
    kind = config["condition"]
    sampling = config.get("sampling", {})
    model = ControllableDFoT(
        timing=kind == "timing",
        balance_text_attention=sampling.get("balance_text_attention", False),
        reweight_blocks=sampling.get("reweight_blocks", "late"),
        reweight_alpha=sampling.get("reweight_alpha"),
        reweight_min_level=sampling.get("reweight_min_level"),
    )
    if kind in ("scene", "joint_scene", "partner"):
        base_name = "samp_base" if kind == "joint_scene" else "hml"
        if pretrained:
            model.load_state_dict(read_tensors(weights_path(base_name)))
        rank = config["training"]["generator"]["rank"]
        if kind == "partner":
            model = Reactor(model, normalizer, rank)
        else:
            from fms.adaptation.scene.conditioning import SceneModel
            model = SceneModel(model, rank, joint_patches=kind == "joint_scene",
                               full_attention=config.get("scene", {}).get("full_attention", False))
    if initialize:
        state = read_tensors(path or weights_path(config["dataset"]))
        missing, extra = model.load_state_dict(state, strict=False)
        trainable = {name for name, param in model.named_parameters() if param.requires_grad}
        allowed_partial = kind in ("scene", "joint_scene", "partner")
        missing = set(missing)
        if extra or (not allowed_partial and missing) or missing & trainable:
            raise ValueError(f"Model tensor mismatch, missing {sorted(missing & trainable or missing)}, extra {extra}")
    return model.to(device)


def save_weights(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    save_file({key: value.detach().cpu().contiguous() for key, value in state.items()}, temporary)
    temporary.replace(path)
