# Inter-X (`interx`) — Cooked Format & Example

Rebuilt by [`scripts/data/prepare_pairs.py inter-x`](../../scripts/data/prepare_pairs.py) from Inter-X `processed/motions/*.h5`, `texts.zip`, ReMoGen `single_person_texts/`, neutral SMPL-X, and `FMS-DATA/inter-x/`.

## Directory Layout

```text
prepared/inter-x/                   # (mirrored in ./example/)
├── manifest.json                   # Train / val / test paired records
├── tmr_manifest.json               # Evaluator manifest for two-person Inter-X Pos10TMR
└── motions/
    └── <pair_id>.npy               # [T, 2, 268] float32 two-person Global-268 motion at 30 Hz
```

## File & Manifest Schema

- **`motions/<pair_id>.npy`**:
  - Shape `[T, 2, 268]` (`float32`, 30 Hz) storing both participants in a shared Y-up world coordinate frame in source participant order (`axis 1`: person 0 and person 1).
- **`manifest.json`**:
  - `records[]`: `{dataset: "interx", id, split, start, end, motion, captions, role_captions}`.
  - `captions`: interaction-level descriptions (used for two-person TMR scoring).
  - `role_captions`: `[person_0_caption, person_1_caption]` individual descriptions (Inter-X reactor generation conditions on the generated participant's individual description).

## Smoke-Test with the Synthetic Example

```bash
fms generate --config interx --manifest data/interx/example/manifest.json \
  --text-only --output outputs/example-interx
```
