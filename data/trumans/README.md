# TRUMANS (`trumans`) — Cooked Format & Example

Rebuilt by [`scripts/data/export_trumans_scenes.py`](../../scripts/data/export_trumans_scenes.py) and [`scripts/data/prepare_scene_repairs.py trumans`](../../scripts/data/prepare_scene_repairs.py) from TRUMANS `Data_release/`, male SMPL-X, and `FMS-DATA/trumans/`.

## Directory Layout

```text
prepared/trumans/                   # (mirrored in ./example/)
├── manifest.json                   # Top-level rest_geometry + VAE/generator train & test records
├── tmr_manifest.json               # Evaluator manifest (6 captions per interval)
├── rest_geometry.npz               # rest: [22, 3] float32, parents: [22] int64 (SMPL-X male FK)
├── motions/
│   └── <part_id>.npy               # [T, 268] float32 Global-268 motion at 30 Hz
├── scenes/
│   └── <scene_id>.npz              # Static room occupancy: [X, Y, Z] bool + bounds: [2, 3] float64
├── scene_tracks/
│   └── <part_id>.npz               # Dynamic moving-object tracks (frames, matrices, names, points, offsets)
└── tmr_positions/
    └── <recording>.npy             # [T_rec, 22, 3] float32 joint positions for TMR training/eval
```

## File & Manifest Schema

- **`manifest.json`**:
  - Top-level `"rest_geometry": "rest_geometry.npz"`.
  - VAE training rows (`training_stages: ["decoder", "encoder"]`): `{dataset, id, split: "train", motion, start, end, peak_frames}`.
  - Generator training & evaluation rows: `{dataset, id, split, start, end, clock_start, motion, scene, scene_tracks?, goal_binding|goal, captions (6 strings), targets?}`.
- **`scene_tracks/<part_id>.npz`**:
  - `frames`: `[K]` `int64` valid frame indices; `matrices`: `[K, M, 4, 4]` `float64` per-object world transforms; `names`: `[M]` object identifiers (`chair:*` or `track:*`); `points`: `[P, 3]` `float64` local object surface points; `offsets`: `[M+1]` `int64` CSR offsets into `points`.
- **`goal_binding`**:
  - Either `{"world": [x, y, z]}` for static goals or object-attached local binding coordinates resolved at the last observed initialization frame.

## Smoke-Test with the Synthetic Example

```bash
fms generate --config trumans --manifest data/trumans/example/manifest.json \
  --output outputs/example-trumans
```
