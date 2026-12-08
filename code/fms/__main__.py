"""Data preparation, model training, streaming inference, and frozen evaluation."""
import argparse
import json
import math
from pathlib import Path

from fms.config import FPS, load_config


def arguments():
    parser = argparse.ArgumentParser(prog="fms", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "train", "train-tmr", "infer", "generate", "evaluate"):
        command = commands.add_parser(action)
        command.add_argument("--config", required=True, help="Dataset name (hml, babel, lingo, trumans, samp, interx, interhuman) or JSON file")
        if action not in ("evaluate", "infer"):
            command.add_argument("--manifest", type=Path, required=True)
        if action != "evaluate":
            command.add_argument("--output", type=Path, required=True)
        if action != "prepare":
            command.add_argument("--device", default="cuda")
        if action in ("train", "infer", "generate"):
            command.add_argument("--codec", type=Path)
            command.add_argument("--seed", type=int, default=1234)
    prepare = commands.choices["prepare"]
    prepare.add_argument("--statistics", action="store_true", help="Fit the A³VAE normalizer on training motions")
    train = commands.choices["train"]
    train.add_argument("--phase", default="all")
    train.add_argument("--initialize", type=Path)
    train.add_argument("--reference", type=Path, help="Frozen actor–reactor denoiser for spatial adaptation")
    train.add_argument("--statistics", type=Path)
    train.add_argument("--spatial-epochs", type=int)
    tmr = commands.choices["train-tmr"]
    tmr.add_argument("--initialize", type=Path, help="Evaluator tensors used to initialize training")
    tmr.add_argument("--decoder", type=Path, help="Matching motion decoder for variational fine-tuning")
    tmr.add_argument("--teacher", type=Path, help="Frozen HML evaluator for BABEL alignment")
    infer = commands.choices["infer"]
    infer.add_argument("--prompt", required=True, help="Text instruction to generate")
    infer.add_argument("--seconds", type=float, required=True, help="Duration to generate in seconds")
    infer.add_argument("--prefix", type=Path, help="Optional observed Global-268 motion prefix (.npy)")
    infer.add_argument("--targets", type=Path, help="Optional JSON list of timed spatial targets")
    infer.add_argument("--weights", type=Path)
    infer.add_argument("--text-profile", choices=("control", "reweighted", "trained"))
    infer.add_argument("--cuda-replay", action="store_true", help="Warm and replay CUDA inference graphs")
    generate = commands.choices["generate"]
    generate.add_argument("--weights", type=Path)
    generate.add_argument("--pose-weights", type=Path)
    generate.add_argument("--bone-offsets", type=Path)
    generate.add_argument("--split", default="test")
    generate.add_argument("--cold", action="store_true")
    generate.add_argument("--valid-length", action="store_true",
                          help="Stop at the annotated motion endpoint within the configured duration")
    generate.add_argument("--text-only", action="store_true")
    generate.add_argument("--text-profile", choices=("control", "reweighted", "trained"))
    generate.add_argument("--cuda-replay", action="store_true", help="Warm and replay CUDA inference graphs")
    evaluate = commands.choices["evaluate"]
    inputs = evaluate.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--motions", type=Path)
    inputs.add_argument("--tracks", type=Path, help="Joint trajectories and evaluation references")
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--view", choices=("full", "suffix"))
    evaluate.add_argument("--motion-references", type=Path)
    evaluate.add_argument("--transitions", type=Path)
    evaluate.add_argument("--evaluator-weights", type=Path)
    evaluate.add_argument("--embeddings", type=Path)
    evaluate.add_argument("--query-weighted-control", action="store_true",
                          help="Score SAMP tracks with equal query means and pooled percentiles")
    args = parser.parse_args()
    if args.action == "infer" and (not math.isfinite(args.seconds) or args.seconds < 1 / FPS):
        infer.error("request at least one 30 Hz frame")
    if args.action == "generate" and args.text_profile is not None and not args.text_only:
        generate.error("--text-profile requires --text-only")
    if args.action == "evaluate":
        if args.tracks is not None and any(value is not None for value in (
                args.view, args.motion_references, args.transitions, args.evaluator_weights, args.embeddings)):
            evaluate.error("--tracks supplies the scoring view and evaluation references")
        if args.query_weighted_control and args.tracks is None:
            evaluate.error("--query-weighted-control requires --tracks")
    return args


def main():
    args = arguments()
    if args.action == "train-tmr":
        from fms.tmr.training import load_training_config, train

        train(load_training_config(args.config), args.manifest, args.output, args.device,
              initialize=args.initialize, decoder_path=args.decoder, teacher_path=args.teacher)
        return
    config = load_config(args.config)
    if args.action == "prepare":
        from fms.manifests import prepare, read_manifest
        prepare(config, args.manifest, args.output)
        if args.statistics:
            from fms.a3vae.feature_statistics import fit_normalizer
            from fms.checkpoints import save_weights
            records = read_manifest(args.output / "manifest.json", split="train", default_dataset=config["dataset"])
            mean, std = fit_normalizer(record for record in records if record.data["dataset"] == config["dataset"])
            save_weights(args.output / "normalizer.safetensors", {"mean": mean, "std": std})
    elif args.action == "train":
        from fms.training import train
        train(config, args.manifest, args.output, args.device, phase=args.phase, initialize=args.initialize,
              codec_path=args.codec, statistics_path=args.statistics, spatial_epochs=args.spatial_epochs, seed=args.seed,
              reference_weights=args.reference)
    elif args.action == "infer":
        from fms.streaming import infer
        infer(config, args.output, args.device, prompt=args.prompt, frames=round(args.seconds * FPS),
              prefix=args.prefix, targets=args.targets, weights=args.weights, codec=args.codec,
              text_profile=args.text_profile, cuda_replay=args.cuda_replay, seed=args.seed)
    elif args.action == "generate":
        import numpy as np

        from fms.streaming import generate
        offsets = np.load(args.bone_offsets, allow_pickle=False) if args.bone_offsets else None
        generate(config, args.manifest, args.output, args.device, split=args.split, cold=args.cold,
                 weights=args.weights, codec=args.codec, predictor=args.pose_weights, seed=args.seed,
                 use_controls=not args.text_only, text_profile=args.text_profile,
                 bone_offsets=offsets, cuda_replay=args.cuda_replay, valid_length=args.valid_length)
    else:
        if args.tracks is not None:
            from fms.evaluation.tracks import evaluate_tracks

            scores = evaluate_tracks(config, args.tracks, args.device,
                                     query_weighted=args.query_weighted_control)
        else:
            from fms.evaluation import evaluate

            scores = evaluate(config, args.motions, args.device, transitions=args.transitions,
                              motion_references=args.motion_references, view=args.view,
                              weights=args.evaluator_weights, embeddings=args.embeddings)
        result = json.dumps(scores, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(result, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
