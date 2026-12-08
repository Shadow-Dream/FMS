"""Fit TMR on reference motion and export weights for frozen evaluation."""

import json
import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fms.checkpoints import read_tensors, save_weights
from fms.config import ROOT, WEIGHTS, text_encoder_settings
from fms.evaluation.metrics import bibo_r_precision
from fms.manifests import read_manifest
from .data import AlignmentDataset, EpochSampler, RetrievalDataset, collate, collate_alignment, fit_normalizer
from .encoders import tmr_architecture
from .encoders.position import PositionTMR
from .objectives import MotionDecoder, alignment_loss, contrastive_loss, variational_loss


def load_training_config(name):
    path = Path(name)
    if not path.is_file():
        path = ROOT / "configs" / "tmr" / f"{name}.json"
    with path.open(encoding="utf-8") as handle:
        profile = json.load(handle)
    with (ROOT / "configs" / "tmr" / "defaults.json").open(encoding="utf-8") as handle:
        defaults = json.load(handle)
    for key, base in defaults.items():
        if isinstance(base, dict) and key in profile:
            profile[key] = {**base, **profile[key]}
    return {**defaults, **profile}


class SentenceFeatures:
    """Reuse frozen sentence embeddings across epochs for negative filtering."""

    def __init__(self, name, device):
        from sentence_transformers import SentenceTransformer

        settings = text_encoder_settings()[name].copy()
        self.model = SentenceTransformer(settings.pop("repo_id"), device=str(device), **settings)
        self.model.eval().requires_grad_(False)
        self.cache = {}

    def __call__(self, captions, device):
        missing = list(dict.fromkeys(text for text in captions if text not in self.cache))
        if missing:
            features = self.model.encode(missing, normalize_embeddings=True, show_progress_bar=False)
            self.cache.update(zip(missing, features))
        return torch.as_tensor(np.stack([self.cache[text] for text in captions]), device=device)


@torch.no_grad()
def change_normalizer(model, decoder, mean, std):
    # Fold the old and new affine maps into the motion input and decoder output
    # so fine-tuning begins with the same embeddings and physical reconstructions.
    old_mean, old_std = model.motion_mean, model.motion_std
    projection = model.motionencoder.skel_embedding
    projection.bias.add_(projection.weight @ ((mean - old_mean) / old_std))
    projection.weight.mul_(std / old_std)
    decoder.final_layer.weight.mul_((old_std / std)[:, None])
    decoder.final_layer.bias.mul_(old_std / std).add_((old_mean - mean) / std)
    old_mean.copy_(mean)
    old_std.copy_(std)


def build_training_models(config, dataset, initialize, decoder_path, teacher_path):
    objective = config["objective"]
    source = config.get("initialize_from")
    if initialize is None and source:
        initialize = WEIGHTS / "tmr" / f"{source}.safetensors"
    if initialize is not None:
        initialize = Path(initialize)
    state = read_tensors(initialize) if initialize is not None else None
    architecture = tmr_architecture(config["dataset"])
    if objective == "alignment":
        if state is None:
            raise ValueError("Supply the preceding evaluator with --initialize.")
        teacher_path = teacher_path or WEIGHTS / "tmr" / "hml.safetensors"
        teacher = PositionTMR(read_tensors(teacher_path), motion_only=True).eval().requires_grad_(False)
        model = architecture(state).requires_grad_(False)
        model.motionencoder.requires_grad_(True)
        if not all(torch.equal(getattr(model, key), getattr(teacher, key))
                   for key in ("motion_mean", "motion_std")):
            raise ValueError("The student and teacher must use the same frozen motion normalization.")
        return model, None, teacher
    if objective == "paired_contrastive":
        return architecture(state), None, None

    decoder = MotionDecoder(paired=objective == "paired_posterior")
    normalizer = config["normalization"]
    statistics = None
    if state is None or normalizer == "refit":
        statistics = fit_normalizer(dataset, config["minimum_std"])
    if state is None:
        return architecture(statistics=statistics), decoder, None

    model = architecture(state)
    decoder_path = Path(decoder_path) if decoder_path else initialize.with_name("decoder.safetensors")
    if not decoder_path.is_file():
        raise FileNotFoundError("Fine-tuning requires the matching TMR decoder. Supply --decoder.")
    decoder.load_state_dict(read_tensors(decoder_path))
    if normalizer == "refit":
        change_normalizer(model, decoder, *statistics)
    return model, decoder, None


def make_scheduler(optimizer, config, updates_per_epoch):
    settings = config.get("schedule")
    if settings is None:
        return None
    total = settings["epochs"] * updates_per_epoch
    warmup = settings.get("warmup_updates", 0)
    if "warmup_ratio" in settings:
        warmup = round(settings["warmup_ratio"] * total)
    if "warmup_epochs" in settings:
        warmup = settings["warmup_epochs"] * updates_per_epoch

    def factor(update):
        if settings["kind"] == "cosine_with_warmup":
            # The contrastive evaluator multiplies cosine decay by linear warmup.
            cosine = 0.5 * (1 + math.cos(math.pi * min(update, total) / total))
            return cosine * min(1.0, (update + 1) / max(1, warmup))
        if update < warmup:
            return (update + settings.get("warmup_offset", 0)) / warmup
        progress = min(1.0, (update - warmup) / max(1, total - warmup))
        floor = settings.get("minimum_ratio", 0.0)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.inference_mode()
def validate(model, loader, settings, device):
    model.eval()
    motion, text = [], [[] for _ in range(settings["captions"])]
    for values, valid, captions in loader:
        motion.append(model.motion(values.to(device), valid.to(device)).float().cpu().numpy())
        for batch, fold in zip(text, zip(*captions), strict=True):
            batch.append(model.text(list(fold)).float().cpu().numpy())
    reference = np.concatenate(motion)
    scores = [
        bibo_r_precision(np.concatenate(fold), reference, seed=settings["seed"],
                         retrieval_batch_size=settings["candidates"])
        for fold in text
    ]
    return {key: float(np.mean([fold[key] for fold in scores])) for key in scores[0]}


def export_evaluator(model, decoder, output):
    # Use the inference schema so frozen encoders can load these tensors directly.
    state = {key: value.detach().cpu() for key, value in model.evaluator_state().items()}
    if decoder is not None:
        save_weights(output / "decoder.safetensors",
                     {key: value.detach().cpu() for key, value in decoder.state_dict().items()})
    save_weights(output / "evaluator.safetensors", state)


def train(config, manifest, output, device, *, initialize=None, decoder_path=None, teacher_path=None):
    output = Path(output)
    device = torch.device(device)
    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    records = read_manifest(manifest, default_dataset=config["dataset"])
    objective = config["objective"]
    aligned = objective == "alignment"
    paired_contrastive = objective == "paired_contrastive"
    data = AlignmentDataset(records, config) if aligned else RetrievalDataset(records, config, training=True)
    validation = config["validation"]
    selection = validation["selection"]
    valid_loader = None
    if selection != "last":
        valid_data = RetrievalDataset(records, config, training=False)
        if len(valid_data) < validation["candidates"]:
            raise ValueError("Validation requires a full pool of distinct candidates.")
        valid_loader = DataLoader(
            valid_data, batch_size=validation["batch_size"],
            collate_fn=partial(collate, sort_by_length=validation["sort_by_length"]),
        )
    model, decoder, teacher = build_training_models(config, data, initialize, decoder_path, teacher_path)
    model.to(device)
    if teacher is not None:
        teacher.to(device)
    parameters = [param for param in model.parameters() if param.requires_grad]
    if decoder is not None:
        decoder.to(device)
        parameters.extend(decoder.parameters())
        sentences = SentenceFeatures(config["loss"]["sentence_encoder"], device)
    generator = torch.Generator()
    collate_batch = collate_alignment if aligned else partial(collate, sort_by_length=config["sort_by_length"])
    loader = DataLoader(
        data, batch_size=config["batch_size"], sampler=EpochSampler(data, config), generator=generator,
        num_workers=config["workers"], collate_fn=collate_batch,
    )
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = make_scheduler(optimizer, config, len(loader))

    output.mkdir(parents=True, exist_ok=True)
    best = -math.inf
    for epoch in range(1, config["epochs"] + 1):
        data.epoch = config["first_sampling_epoch"] + epoch - 1
        generator.manual_seed(config["seed"] + epoch)
        model.train()
        if aligned:
            model.textencoder.eval()
        total = torch.zeros((), device=device)
        for values, valid, context in loader:
            values, valid = values.to(device), valid.to(device)
            optimizer.zero_grad(set_to_none=True)
            if aligned:
                # Both views of a sample stay in the same microbatch. Weight each
                # mean by its sample count so short batches preserve the objective.
                reference = context.to(device)
                microbatch = config["microbatch_size"]
                for start in range(0, len(values), microbatch):
                    rows = slice(start, start + microbatch)
                    batch_mask = valid[rows]
                    frames = int(batch_mask.sum(dim=1).max())
                    loss = alignment_loss(model, teacher, values[rows, :frames],
                                          reference[rows, :frames], batch_mask[:, :frames])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite representation-alignment loss.")
                    weighted = loss * (len(values[rows]) / len(values))
                    weighted.backward()
                    total += weighted.detach() * len(values)
            else:
                captions = [row[0] for row in context]
                semantic = None if paired_contrastive else sentences(captions, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config["precision"] == "bf16"):
                    if paired_contrastive:
                        loss = contrastive_loss(model, values, valid, captions)
                    else:
                        loss = variational_loss(model, decoder, values, valid, captions, semantic, config["loss"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite TMR training loss.")
                loss.backward()
                total += loss.detach() * len(values)
            if config["gradient_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(parameters, config["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        report = {"epoch": epoch, "loss": float(total / len(data))}
        final = epoch == config["epochs"]
        validate_now = final or epoch % validation["every"] == 0 or (epoch == 1 and validation.get("first_epoch"))
        if valid_loader is not None and validate_now:
            scores = validate(model, valid_loader, validation, device)
            report["validation"] = scores
            score = (np.mean([scores[f"r_precision_top{k}"] for k in (1, 2, 3)])
                     if selection == "mean" else scores[f"r_precision_top{selection}"])
            if score > best:
                best = score
                export_evaluator(model, decoder, output)
        elif valid_loader is None and final:
            export_evaluator(model, decoder, output)
        print(json.dumps(report, allow_nan=False), flush=True)
