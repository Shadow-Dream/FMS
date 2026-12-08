# Prepared Dataset Layouts and Examples

This directory documents the cooked directory layouts, manifest schemas, and binary array formats expected by `fms train`, `fms generate`, `fms evaluate`, and `fms train-tmr` across all seven datasets.

Each dataset folder contains:
- `README.md` — exact prepared directory tree, manifest JSON fields, array shapes/dtypes, and preparation commands.
- `example/` — small, **100% synthetic** schema-valid example files (zero upstream copyrighted motion or body-model data) showing the exact file layout so you can inspect every field and run end-to-end smoke tests immediately.

| Dataset | Folder | Motion shape | Extra cooked assets |
| --- | --- | --- | --- |
| HumanML3D (`hml`) | [hml/](hml/README.md) | `[T, 268]` `float32` | `control_*.json`, `controls/<task>/*.npz`, `train_bone_offsets.npy` |
| BABEL (`babel`) | [babel/](babel/README.md) | `[T, 268]` (train) / `[T, 22, 3]` (cold test) | `bone_offsets.npy`, `*_control.npz`, `motion_references.npz`, `transition_references.npz` |
| LINGO (`lingo`) | [lingo/](lingo/README.md) | `[T, 268]` `float32` | `rest_geometry.npz`, `scenes/*.npz`, `tmr_manifest.json` |
| TRUMANS (`trumans`) | [trumans/](trumans/README.md) | `[T, 268]` `float32` | `rest_geometry.npz`, `scenes/*.npz`, `scene_tracks/*.npz`, `tmr_positions/*.npy`, `tmr_manifest.json` |
| SAMP (`samp`) | [samp/](samp/README.md) | `[T, 268]` `float32` | `scenes/*.npz`, `pelvis_trajectory`, `tmr_manifest.json` |
| Inter-X (`interx`) | [interx/](interx/README.md) | `[T, 2, 268]` `float32` | `role_captions`, `tmr_manifest.json` |
| InterHuman (`interhuman`) | [interhuman/](interhuman/README.md) | `[T, 2, 268]` `float32` | `effective_frames`, `role_captions`, `tmr_manifest.json` |

## Shared Global-268 Motion Format (30 Hz, Y-up, meters)

All cooked single-person motion arrays have shape `[T, 268]` (`float32`, 30 fps); two-person interaction arrays have shape `[T, 2, 268]` (`float32`, 30 fps):

| Columns | Dimension | Content |
| --- | --- | --- |
| `0:66` | `22 × 3` | World-space XYZ positions of 22 SMPL/SMPL-X body joints (meters, Y-up) |
| `66:132` | `22 × 3` | Per-frame joint displacements `p[t] - p[t-1]` (`0` at `t = 0`) |
| `132:138` | `6` | Root orientation in 6D rotation representation (first two matrix rows) |
| `138:264` | `21 × 6` | Parent-relative local joint rotations in 6D representation |
| `264:268` | `4` | Binary foot-contact indicators (left/right ankle and toe) |

To rebuild full datasets locally from upstream releases and [FMS-DATA](https://huggingface.co/datasets/Future-Driven-Motion-Streaming/FMS-DATA), follow [scripts/data/README.md](../scripts/data/README.md).
