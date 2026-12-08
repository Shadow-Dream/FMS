# InterHuman (`interhuman`) — Cooked Format & Example

Rebuilt by [`scripts/data/prepare_pairs.py interhuman`](../../scripts/data/prepare_pairs.py) from InterHuman (`InterGen`), `in2IN_data.zip`, and `FMS-DATA/interhuman/`.

## Directory Layout

```text
prepared/interhuman/                # (mirrored in ./example/)
├── manifest.json                   # Train / val / test paired records
├── tmr_manifest.json               # Evaluator manifest for two-person InterHuman Pos10TMR
└── motions/
    └── <pair_id>.npy               # [T, 2, 268] float32 two-person Global-268 motion at 30 Hz
```

## File & Manifest Schema

- **`motions/<pair_id>.npy`**:
  - Shape `[T, 2, 268]` (`float32`, 30 Hz) storing both participants in a shared Y-up world coordinate frame.
- **`manifest.json`**:
  - `records[]`: `{dataset: "interhuman", id, split, start, end, effective_frames, motion, captions, role_captions}`.
  - `effective_frames`: valid non-static frame count used to select eligible evaluation pairs.
  - `captions`: interaction-level descriptions (used by InterHuman generation for both reactor directions).
  - `role_captions`: `[person_0_caption, person_1_caption]` individual participant descriptions (sampled with 50% probability during training).

## Smoke-Test with the Synthetic Example

```bash
fms generate --config interhuman --manifest data/interhuman/example/manifest.json \
  --text-only --output outputs/example-interhuman
```
