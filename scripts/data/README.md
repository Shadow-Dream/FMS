# Dataset preparation

## Setup

Run the commands from the FMS GitHub checkout. Put the original releases under `data/upstream/`. The scripts read FMS annotations, patches, and indices from `data/fms-data/` and write locally rebuilt motions and manifests under `prepared/`. [FMS-DATA](https://huggingface.co/datasets/Future-Driven-Motion-Streaming/FMS-DATA)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/data/requirements.txt huggingface_hub
hf download Future-Driven-Motion-Streaming/FMS-DATA --repo-type dataset --local-dir data/fms-data
```

Pass `--release <path-to-dataset-metadata>` when the metadata is stored elsewhere. For example, point HumanML3D preparation to the `hml/` subdirectory of your FMS-DATA checkout.

## HumanML3D

Use MotionStreamer's 30 Hz HumanML3D release. The script reads `motion_data/<id>.npy` and `texts/<id>.txt` and selects IDs from `hml/split/`. It converts the released features to Global-268 and checks test membership and lengths against `hml/test_cohort.json`. [MotionStreamer](https://github.com/zju3dv/MotionStreamer) · [HumanML3D](https://github.com/EricGuo5513/HumanML3D) · [AMASS](https://amass.is.tue.mpg.de/)

```bash
python scripts/data/prepare_hml.py --source data/upstream/humanml3d_272 --output prepared/hml
```

The cohort contains every AMASS-subset test motion at least two seconds long. It records the full source length and the evaluation length capped at 300 frames. The continuation protocol observes the first 30 frames.

## BABEL

Use the TEACH 30 Hz `babel-smplh-30fps-male/train.pth.tar` built from BABEL and AMASS for training. For the held-out reference, generate the neutral AMASS joint files at 20 Hz using the AMASS preparation in FrankenMotion and use `new_joints/000021.npy` from HumanML3D for target joint lengths. [BABEL](https://babel.is.tue.mpg.de/) · [AMASS](https://amass.is.tue.mpg.de/) · [TEACH](https://github.com/atnikos/teach) · [FrankenMotion](https://github.com/Coral79/FrankenMotion-Code) · [HumanML3D](https://github.com/EricGuo5513/HumanML3D)

```bash
python scripts/data/prepare_babel.py \
  --train-archive data/upstream/babel-smplh-30fps-male/train.pth.tar \
  --source data/upstream/AMASS_20.0_fps_nh_smpljoints_neutral_nobetas \
  --humanml-template data/upstream/HumanML3D/new_joints/000021.npy \
  --output prepared/babel
```

`--train-archive` rebuilds the 30 Hz training motions for the action and transition annotations. `--source` binds the 28 held-out stream schedules to their source intervals and writes 10 Hz action and transition reference windows plus the 30 Hz world trajectories used for control. The stream clock uses 60 ticks per second to preserve the original annotation times. Each 30 Hz switch occurs at the first frame at or after the boundary. Sample every third frame of `control_reference30.npz` at joints `[0, 10, 11, 15, 20, 21]` for the XYZ controls used in evaluation.

## InterHuman

The InterGen release root contains `motions/`, `motions_processed/person1/`, `motions_processed/person2/`, and `annots/`. Use the in2IN archive containing `data/annots_individual/` for original role captions. In `pairs.jsonl`, `roles` is ordered by source participant. Each entry stores revised text or references an original by `source_person`. [InterHuman via InterGen](https://github.com/tr3e/InterGen) · [in2IN](https://github.com/pabloruizponce/in2IN)

```bash
python scripts/data/prepare_pairs.py interhuman \
  --source data/upstream/InterHuman --in2in data/upstream/in2IN_data.zip \
  --output prepared/interhuman
```

The script preserves the common coordinate frame and outputs `[T, 2, 268]` arrays. The transition count used to select eligible evaluation pairs is recorded as `effective_frames`.

## Inter-X

Use the Inter-X layout with `processed/motions/{train,val,test}.h5` and `annots/interaction_order.pkl`. Supply the extracted official `texts_processed/` directory, ReMoGen's `single_person_texts/` directory, and the neutral SMPL-X model. [Inter-X](https://github.com/liangxuy/Inter-X) · [ReMoGen](https://github.com/4DVLab/ReMoGen) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

```bash
python scripts/data/prepare_pairs.py inter-x \
  --source data/upstream/Inter-X --interx-texts data/upstream/Inter-X/processed/texts_processed \
  --remogen data/upstream/ReMoGen/single_person_texts --smplx data/upstream/models/SMPLX_NEUTRAL.npz \
  --output prepared/inter-x
```

Both participants remain in source order. The script assigns actor and reactor captions with the original interaction-order field and restores the shared floor height before conversion.

## LINGO

Use the official LINGO `dataset/` root with `human_orient.npy`, `human_pose.npy`, `transl_aligned.npy`, `start_idx.npy`, `end_idx.npy`, `text_aug.pkl`, `scene_name.pkl`, and `Scene/`. Use the neutral SMPL-X body model with SHA-256 `376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992`. Source pose and frame-index hashes are in `lingo/source_checksums.sha256`. [LINGO](https://github.com/mileret/lingo-release) · [ReMoGen](https://github.com/4DVLab/ReMoGen) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

```bash
python scripts/data/prepare_scene_repairs.py lingo --source data/upstream/LINGO/dataset \
  --smplx data/upstream/models/SMPLX_NEUTRAL.npz --output prepared/lingo
```

`records.jsonl` ties each retained action to its original annotation index, half-open frame interval, split, scene and valid history. The script applies the motion and history patches, then recomputes displacement and contact channels. Captions are read from the original annotation index. The excluded list records complete removed actions. The generation index includes 3,198 test actions and 1,600 validation actions.

## TRUMANS

Use the extracted `Data_release/` root with `seg_name.npy`, `frame_id.npy`, `human_joints.npy`, `human_orient.npy`, `human_pose.npy`, `scene_list.npy` and `scene_flag.npy`. Keep the original `Scene/`, `Scene_mesh/`, `Object_all/` and `Object_chairs/` directories in that tree. The manifest refers to these assets by source scene ID and native array bounds. [TRUMANS](https://github.com/jnnan/trumans_utils)

```bash
python scripts/data/prepare_scene_repairs.py trumans --source data/upstream/TRUMANS/Data_release \
  --output prepared/trumans
```

The manifest preserves recording IDs, original 30 Hz frame bounds, split and scene. `captions.jsonl` stores each enhanced caption set once. `annotations.jsonl` maps it onto retained parts and provides the clip-local caption ranges, complete-event caption indices, and target bindings. `excluded.jsonl` records removed source intervals. The generation index retains the validation and held-out test queries.

For both LINGO and TRUMANS, `repairs.npz` contains two arrays, `index` and `value`. Each patch field in `records.jsonl` specifies an offset and count into those arrays. Indices refer to the flattened `[T, 268]` pose array of the named interval. A count of zero uses the corresponding original pose values.

## SAMP

Use the original SAMP motion archive `pkl.zip` and the male SMPL-X model. The metadata binds six descriptions to each annotated interval and records the pelvis registration needed to align the original motions with the original furniture placement. For scene tasks, obtain the official Unity project and export the referenced furniture from its supplied scene files. The training and test selection follows TeSMo. [SAMP](https://samp.is.tue.mpg.de/) · [SAMP Unity project](https://github.com/mohamedhassanmus/SAMP) · [TeSMo](https://github.com/nv-tlabs/tesmo) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

```bash
python -m pip install UnityPy==1.25.0
python scripts/data/read_samp_scenes.py --source data/upstream/SAMP-unity --output prepared/samp-scenes.json
blender --background --python-exit-code 1 --python scripts/data/export_samp_scenes.py -- \
  --source data/upstream/SAMP-unity --bindings prepared/samp-scenes.json --output prepared/samp-meshes
python scripts/data/prepare_samp.py --source data/upstream/SAMP/pkl.zip \
  --smplx data/upstream/models/SMPLX_MALE.npz --scenes prepared/samp-meshes --output prepared/samp
```

Use Blender 5.1.2 for the scene export. With `--scenes`, the output manifest includes the local mesh path and world-coordinate object goal. The test query index binds 150 descriptions to 25 held-out segments and preserves the registered world offsets and prefix lengths.
