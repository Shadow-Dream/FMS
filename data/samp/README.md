# SAMP (`samp`) — Cooked Format & Example

Rebuilt by [`scripts/data/export_samp_scenes.py`](../../scripts/data/export_samp_scenes.py) and [`scripts/data/prepare_samp.py`](../../scripts/data/prepare_samp.py) from SAMP `pkl.zip`, the official SAMP Unity scenes, male SMPL-X, and `FMS-DATA/samp/`.

## Directory Layout

```text
prepared/samp/                      # (mirrored in ./example/)
├── manifest.json                   # Train/test records (+ optional HML replay rows)
├── tmr_manifest.json               # Evaluator manifest for SAMP Pos10TMR
├── motions/
│   └── <recording_id>.npy          # [T, 268] float32 Global-268 motion at 30 Hz
└── scenes/
    └── <recording_id>.npz          # occupancy: [X, Y, Z] bool, bounds: [2, 3] float64, outside_occupied: bool
```

## File & Manifest Schema

- **`manifest.json`**:
  - `records[]`: `{dataset: "samp", id, split, start, end, motion, scene?, captions (6 strings)}` plus on test rows:
    - `goal`: `[x, y, z]` world-space interaction goal.
    - `pelvis_trajectory`: list of `{frame, position: [x, y, z]}` waypoints at 10 Hz (every 3 frames after the 1 s prefix, plus the final frame) supplied to the frozen SAMP pose predictor and TTO.
- **`scenes/<recording_id>.npz`**:
  - `occupancy`: 3D boolean furniture occupancy grid; `bounds`: `[2, 3]` `float64`; `outside_occupied`: `bool` (`False` for SAMP open-space crops).

## Smoke-Test with the Synthetic Example

```bash
fms generate --config samp --manifest data/samp/example/manifest.json \
  --output outputs/example-samp
```
