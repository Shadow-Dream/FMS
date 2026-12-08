# LINGO (`lingo`) — Cooked Format & Example

Rebuilt by [`scripts/data/prepare_scene_repairs.py lingo`](../../scripts/data/prepare_scene_repairs.py) from the official LINGO `dataset/` release, neutral SMPL-X, and `FMS-DATA/lingo/`.

## Directory Layout

```text
prepared/lingo/                     # (mirrored in ./example/)
├── manifest.json                   # Top-level rest_geometry + train/val/test records
├── tmr_manifest.json               # Evaluator manifest for dedicated LINGO Pos10TMR
├── rest_geometry.npz               # rest: [22, 3] float32, parents: [22] int64 (SMPL-X neutral FK)
├── motions/
│   └── <id>.npy                    # [T, 268] float32 Global-268 motion at 30 Hz (history + action)
└── scenes/
    └── <scene_id>.npz              # occupancy: [X, Y, Z] bool, bounds: [2, 3] float64
```

## File & Manifest Schema

- **`manifest.json`**:
  - Top-level `"rest_geometry": "rest_geometry.npz"` (required for articulated SMPL-X FK in TTO).
  - `records[]`: `{dataset: "lingo", id, split, start, end, history_start, clock_start, motion, scene, captions}` plus `goal: [x, y, z]` and `targets: [{frame, joint, position, axes, heading?}]` on evaluation rows.
- **`scenes/<scene_id>.npz`**:
  - `occupancy`: 3D boolean voxel grid (Y-up world frame).
  - `bounds`: `[[x_min, y_min, z_min], [x_max, y_max, z_max]]` (`float64`, meters).
- **`rest_geometry.npz`**:
  - `rest`: `[22, 3]` `float32` rest joint positions; `parents`: `[22]` `int64` kinematic parent indices.

## Smoke-Test with the Synthetic Example

```bash
fms generate --config lingo --manifest data/lingo/example/manifest.json \
  --output outputs/example-lingo
```
