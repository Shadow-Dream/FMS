"""Run text-only BABEL streaming inference from a manifest or timed instruction schedule."""

import argparse
import json
from pathlib import Path

import numpy as np

from fms.config import FPS, FRAME_DIM, FUTURE_FRAMES, load_config
from fms.streaming import StreamingGenerator, generate


def parse_schedule(items, schedule_path):
    if schedule_path is not None:
        raw = json.loads(schedule_path.read_text(encoding="utf-8"))
        return [(str(row["text"]).strip(), float(row["seconds"])) for row in raw]
    schedule = []
    for item in items:
        text, duration = item.rsplit(":", 1)
        seconds = float(duration)
        if not text.strip() or not np.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid instruction entry: {item!r}. Expected 'text:seconds'.")
        schedule.append((text.strip(), seconds))
    return schedule


def run_schedule(config, schedule, output, *, device, weights=None, codec=None, seed=1234, cuda_replay=False):
    generator = StreamingGenerator(config, device, weights=weights, codec=codec, use_controls=False)
    if cuda_replay:
        generator.enable_cuda_replay()
    history = np.empty((0, FRAME_DIM), dtype=np.float32)
    retained = history.copy()
    command = (
        np.zeros((FUTURE_FRAMES, FRAME_DIM), dtype=np.float32),
        np.zeros((FUTURE_FRAMES, FRAME_DIM), dtype=bool),
        np.zeros((FUTURE_FRAMES, 2), dtype=np.float32),
        np.zeros((FUTURE_FRAMES, 2), dtype=bool),
    )
    chunks, texts, intervals = [], [], []
    position, update = 0, 0
    for text, seconds in schedule:
        frames = max(1, round(seconds * FPS))
        start = position
        texts.append(text)
        intervals.append([start, start + frames])
        while position < start + frames:
            commit = min(generator.settings["commit"], start + frames - position)
            future = generator.step(
                history, retained, text, command, length=FUTURE_FRAMES, commit=commit,
                elapsed=(position - start) / FPS, duration=frames / FPS,
                update=update, noise_seed=seed + position,
            )
            executed = future[:commit].copy()
            chunks.append(executed)
            history = np.concatenate((history, executed), axis=0)[-FPS:]
            retained = generator.retain(retained, future, commit)
            position += commit
            update += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as destination:
        np.savez_compressed(
            destination,
            motion=np.concatenate(chunks, axis=0),
            fps=FPS,
            captions=np.asarray(texts),
            intervals=np.asarray(intervals, dtype=np.int32),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="babel_text", help="Config name or JSON path")
    parser.add_argument("--manifest", type=Path, help="BABEL manifest.json for batch cold-start generation")
    parser.add_argument("--split", default="test", help="Manifest split when using --manifest")
    parser.add_argument("--instruction", action="append", default=[],
                        help="Timed instruction formatted as 'text:seconds' (repeatable)")
    parser.add_argument("--schedule", type=Path, help="JSON list of {text, seconds} entries")
    parser.add_argument("--weights", type=Path, help="Optional generator .safetensors path")
    parser.add_argument("--codec", type=Path, help="Optional VAE .safetensors path")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory (for --manifest) or .npz path (for timed instructions)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cuda-replay", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.manifest is not None:
        generate(
            config, args.manifest, args.output, args.device,
            split=args.split, cold=True, weights=args.weights, codec=args.codec,
            seed=args.seed, use_controls=False, cuda_replay=args.cuda_replay,
        )
        return

    schedule = parse_schedule(args.instruction, args.schedule)
    if not schedule:
        parser.error("Provide --manifest, --schedule, or at least one --instruction 'text:seconds'.")
    run_schedule(
        config, schedule, args.output,
        device=args.device, weights=args.weights, codec=args.codec,
        seed=args.seed, cuda_replay=args.cuda_replay,
    )


if __name__ == "__main__":
    main()
