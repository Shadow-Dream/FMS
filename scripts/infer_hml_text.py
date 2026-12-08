"""Run text-only HumanML3D streaming inference from a manifest or single prompt."""

import argparse
from pathlib import Path

from fms.config import FPS, load_config
from fms.streaming import generate, infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="hml_text", help="Config name or JSON path")
    parser.add_argument("--manifest", type=Path, help="HumanML3D manifest.json for batch generation")
    parser.add_argument("--split", default="test", help="Manifest split when using --manifest")
    parser.add_argument("--cold", action="store_true", help="Start manifest generation from empty history")
    parser.add_argument("--valid-length", action="store_true", help="Stop at each record's reference duration")
    parser.add_argument("--prompt", help="Text prompt for single-clip streaming inference")
    parser.add_argument("--seconds", type=float, default=6.0, help="Generated duration in seconds for --prompt")
    parser.add_argument("--prefix", type=Path, help="Optional observed history .npy/.npz for --prompt")
    parser.add_argument("--weights", type=Path, help="Optional generator .safetensors path")
    parser.add_argument("--codec", type=Path, help="Optional VAE .safetensors path")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory (for --manifest) or .npy path (for --prompt)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cuda-replay", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.manifest is not None:
        generate(
            config, args.manifest, args.output, args.device,
            split=args.split, cold=args.cold, weights=args.weights, codec=args.codec,
            seed=args.seed, use_controls=False, valid_length=args.valid_length,
            cuda_replay=args.cuda_replay,
        )
        return

    if not args.prompt:
        parser.error("Provide either --manifest or --prompt.")
    frames = max(1, round(args.seconds * FPS))
    infer(
        config, args.output, args.device,
        prompt=args.prompt, frames=frames, prefix=args.prefix, targets=None,
        weights=args.weights, codec=args.codec, cuda_replay=args.cuda_replay, seed=args.seed,
    )


if __name__ == "__main__":
    main()
