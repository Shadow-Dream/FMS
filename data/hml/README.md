# HumanML3D (`hml`) — Cooked Format & Example

Rebuilt by [`scripts/data/prepare_hml.py`](../../scripts/data/prepare_hml.py) from MotionStreamer's 30 Hz HumanML3D release and `FMS-DATA/hml/`.

## Directory Layout

```text
prepared/hml/                       # (mirrored in ./example/)
├── manifest.json                   # Train / val / test split manifest
├── control_root_xyz.json           # Spatial control test manifest (Root XYZ)
├── control_root_xz.json            # Spatial control test manifest (Root XZ)
├── control_dense.json              # Spatial control test manifest (Dense trajectories)
├── control_sparse.json             # Spatial control test manifest (Sparse keyframes)
├── control_full_body.json          # Spatial control test manifest (Full-body pose)
├── train_bone_offsets.npy          # [22, 3] float32 fitted bone offsets (used by BABEL)
├── motions/
│   └── <id>.npy                    # [T, 268] float32 Global-268 motion at 30 Hz
└── controls/
    └── <task>/
        └── <id>.npz                # values: [T, 268] float32, mask: [T, 268] bool
```

## File & Manifest Schema

- **`manifest.json`**:
  - `dataset`: `"hml"`
  - `records[]`: `{dataset, id, split, start, end, motion, captions}`
- **`control_<task>.json`**:
  - Same test records as `manifest.json`, with `end` clipped to the evaluated duration and an extra `"control": "controls/<task>/<id>.npz"` field.
- **`controls/<task>/<id>.npz`**:
  - `values`: `[T, 268]` `float32` world-space target joint positions placed in columns `0:66`.
  - `mask`: `[T, 268]` `bool` indicating constrained joint-axis entries.

## Smoke-Test with the Synthetic Example

```bash
# Text-only streaming generation
fms generate --config hml --manifest data/hml/example/manifest.json \
  --text-only --output outputs/example-hml-text

# Spatially controlled streaming generation (Root XYZ + TTO)
fms generate --config hml --manifest data/hml/example/control_root_xyz.json \
  --output outputs/example-hml-ctrl
```
