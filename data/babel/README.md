# BABEL (`babel`) — Cooked Format & Example

Rebuilt by [`scripts/data/prepare_babel.py`](../../scripts/data/prepare_babel.py) (and [`prepare_babel_evaluator.py`](../../scripts/data/prepare_babel_evaluator.py) for TMR training) from TEACH 30 Hz BABEL + AMASS + `FMS-DATA/babel/`.

## Directory Layout

```text
prepared/babel/                     # (mirrored in ./example/)
├── manifest.json                   # Top-level bone_offsets + train/test records
├── bone_offsets.npy                # [22, 3] float32 fixed body template offsets
├── motions/
│   └── <babel_id>.npy              # [T, 268] float32 training recordings at 30 Hz
├── <stream>_reference.npy          # [T, 22, 3] float32 cold-start test reference XYZ
├── <stream>_control.npz            # values: [T, 268] float32, mask: [T, 268] bool (10 Hz 6-joint targets)
├── motion_references.npz           # motion: [N, T_max, 22, 3] float32, lengths: [N] int32
└── transition_references.npz       # motion: [M, T_max, 22, 3] float32, lengths: [M] int32
```

## File & Manifest Schema

- **`manifest.json`**:
  - Top-level `"bone_offsets": "bone_offsets.npy"` (required for controlled BABEL TTO and damped least-squares pose projection).
  - Training `records[]`: `{dataset: "babel"|"hml", id, split: "train", start, end, motion, captions, instructions}` (HML replay rows link into `prepared/hml/`).
  - Cold-start test `records[]`: `{dataset: "babel", id, split: "test", start, end, motion, reference_xyz: true, control, captions, instructions}` where each instruction is `{start, end, text}` in 30 Hz frames covering `[start, end)` contiguously.
- **`<stream>_control.npz`**:
  - `values`: `[T, 268]` `float32`, `mask`: `[T, 268]` `bool` specifying world-space XYZ targets at 10 Hz for pelvis (`0`), feet (`10, 11`), head (`15`), and wrists (`20, 21`).
- **`motion_references.npz` / `transition_references.npz`**:
  - Used by `fms evaluate --config babel --motion-references ... --transitions ...` to compute Motion FID and Transition FID.

## Smoke-Test with the Synthetic Example

```bash
# Text-only streaming with attention reweighting
fms generate --config babel --manifest data/babel/example/manifest.json \
  --cold --text-only --text-profile reweighted --output outputs/example-babel-text

# Six-joint spatially controlled streaming (build libpose_projection.so first; see code/README.md)
fms generate --config babel --manifest data/babel/example/manifest.json \
  --cold --output outputs/example-babel-ctrl
```
