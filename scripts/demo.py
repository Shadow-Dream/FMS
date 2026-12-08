"""Change timed instructions interactively and save a BABEL motion stream."""

import argparse
from pathlib import Path

import numpy as np

from fms.config import FPS, FRAME_DIM, FUTURE_FRAMES, load_config
from fms.streaming import StreamingGenerator


def record_stream(generator, output, seed):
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
    print("Enter an instruction and press Enter. Submit an empty instruction to save.")
    try:
        while text := input("Instruction: ").strip():
            try:
                duration = float(input("Duration in seconds: "))
                if not np.isfinite(duration) or duration <= 0:
                    raise ValueError
                frames = max(1, round(duration * FPS))
            except (ValueError, OverflowError):
                print("Enter a positive duration in seconds.")
                continue
            start = position
            texts.append(text)
            intervals.append([start, start])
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
                intervals[-1][1] = position
            print(f"Generated through {position / FPS:.2f} s")
    except (EOFError, KeyboardInterrupt):
        pass
    if not chunks:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    valid = [index for index, (start, end) in enumerate(intervals) if end > start]
    with output.open("wb") as destination:
        np.savez_compressed(destination, motion=np.concatenate(chunks), fps=FPS,
                            captions=np.asarray(texts)[valid], intervals=np.asarray(intervals)[valid])
    print(f"Saved {position} frames to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bone-offsets", type=Path, required=True, help="Prepared BABEL bone_offsets.npy")
    parser.add_argument("--output", type=Path, required=True, help="Path for the recorded .npz stream")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--codec", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    offsets = np.load(args.bone_offsets, allow_pickle=False)
    generator = StreamingGenerator(load_config("babel"), args.device, weights=args.weights,
                                   codec=args.codec, bone_offsets=offsets, use_controls=False)
    record_stream(generator, args.output, args.seed)


if __name__ == "__main__":
    main()
