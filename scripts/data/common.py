"""Helpers for materializing FMS dataset metadata and features locally."""

import json
import os
from pathlib import Path

import numpy as np


RELEASE = Path(__file__).resolve().parents[2] / "data" / "fms-data"


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_manifest(output, dataset, records, *, name="manifest.json", **metadata):
    data = {"dataset": dataset, "fps": 30, "records": records, **metadata}
    path = output / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(records):,} {dataset} records in {path}")


def save_motion(output, folder, identifier, motion):
    if Path(identifier).name != identifier or identifier in ("", ".", ".."):
        raise ValueError(f"Invalid sequence ID {identifier!r}")
    if motion.shape[-1] != 268 or motion.dtype != np.float32 or not np.isfinite(motion).all():
        raise ValueError(f"Invalid Global-268 data for {identifier}")
    relative = Path(folder) / f"{identifier}.npy"
    (output / folder).mkdir(exist_ok=True)
    np.save(output / relative, motion, allow_pickle=False)
    return relative.as_posix()


def load_array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def humanml_replay(manifest, output):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    rows = []
    for row in data["records"]:
        if row["split"] != "train":
            continue
        if row.get("dataset", data.get("dataset")) != "hml":
            raise ValueError("The replay manifest must contain HumanML3D training motions")
        path = (manifest.parent / row["motion"]).resolve(strict=True)
        rows.append({**row, "dataset": "hml", "motion": os.path.relpath(path, output.resolve())})
    if not rows:
        raise ValueError("The replay manifest has no HumanML3D training records")
    return rows


def parser_for(dataset, source_help):
    import argparse

    parser = argparse.ArgumentParser(description=f"Prepare {dataset} data from the official release.")
    parser.add_argument("--source", type=Path, required=True, help=source_help)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--release", type=Path, default=RELEASE / dataset, help="FMS metadata directory")
    return parser
