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

The model commands read the generated `manifest.json` and its relative file paths. When preparation writes a `tmr_manifest.json`, pass that file to `train-tmr`.

```text
data/
  upstream/      Original data from each dataset publisher
  fms-data/      FMS annotations, repairs, and indices
prepared/
  hml/           Locally reconstructed HumanML3D data and manifests
  babel/         Locally reconstructed BABEL data and manifests
  interhuman/
  inter-x/
  lingo/
  trumans/
  samp/
```

## HumanML3D

Use MotionStreamer's 30 Hz HumanML3D release. The script reads `motion_data/<id>.npy` and `texts/<id>.txt` and selects IDs from `hml/split/`. It converts the released features to Global-268 and checks test membership and lengths against `hml/test_cohort.json`. [MotionStreamer](https://github.com/zju3dv/MotionStreamer) · [HumanML3D](https://github.com/EricGuo5513/HumanML3D) · [AMASS](https://amass.is.tue.mpg.de/)

```bash
python scripts/data/prepare_hml.py --source data/upstream/humanml3d_272 --output prepared/hml
```

The main manifest covers the source splits. For the test split, the script also generates the five spatial-control test manifests (`control_root_xyz.json`, `control_root_xz.json`, `control_dense.json`, `control_sparse.json`, and `control_full_body.json`) deterministically using `--seed 1234` (or an optional custom `--controls` JSONL). It also fits the body template for BABEL from the HumanML3D training motions.

## BABEL

Use the TEACH 30 Hz `babel-smplh-30fps-male/train.pth.tar` built from BABEL and AMASS for training. For the held-out reference, generate the neutral AMASS joint files at 20 Hz using the AMASS preparation in FrankenMotion and use `new_joints/000021.npy` from HumanML3D for target joint lengths. [BABEL](https://babel.is.tue.mpg.de/) · [AMASS](https://amass.is.tue.mpg.de/) · [TEACH](https://github.com/atnikos/teach) · [FrankenMotion](https://github.com/Coral79/FrankenMotion-Code) · [HumanML3D](https://github.com/EricGuo5513/HumanML3D)

```bash
python scripts/data/prepare_babel.py \
  --train-archive data/upstream/babel-smplh-30fps-male/train.pth.tar \
  --train-annotations data/upstream/babel-v1.0/train.json \
  --humanml-manifest prepared/hml/manifest.json \
  --source data/upstream/AMASS_20.0_fps_nh_smpljoints_neutral_nobetas \
  --humanml-template data/upstream/HumanML3D/new_joints/000021.npy \
  --output prepared/babel
```

`--train-archive` prepares the annotated training actions and transitions and links the HumanML3D replay records. `--source` prepares the 28 held-out streams with timed instructions and 10 Hz world-space targets for the pelvis, feet, head, and wrists. The script preserves annotation times on a 60 Hz clock and writes `motion_references.npz` and `transition_references.npz` for evaluation.

For evaluator training, use the original 20 Hz HumanML3D root with `new_joints/` and `new_joint_vecs/` along with both prepared training directories.

```bash
python scripts/data/prepare_babel_evaluator.py \
  --humanml data/upstream/HumanML3D --hml-prepared prepared/hml --babel-prepared prepared/babel \
  --train-archive data/upstream/babel-smplh-30fps-male/train.pth.tar --output prepared/babel-tmr
```

## InterHuman

The InterGen release root contains `motions/`, `motions_processed/person1/`, `motions_processed/person2/`, and `annots/`. Use the in2IN archive containing `data/annots_individual/` for original role captions. In `pairs.jsonl`, `roles` is ordered by source participant. Each entry stores revised text or references an original by `source_person`. [InterHuman via InterGen](https://github.com/tr3e/InterGen) · [in2IN](https://github.com/pabloruizponce/in2IN)

```bash
python scripts/data/prepare_pairs.py interhuman \
  --source data/upstream/InterHuman --in2in data/upstream/in2IN_data.zip \
  --output prepared/interhuman
```

The script preserves the common coordinate frame and outputs `[T, 2, 268]` arrays. The transition count used to select eligible evaluation pairs is recorded as `effective_frames`.

## Inter-X

Use the Inter-X layout with `processed/motions/{train,val,test}.h5` and `annots/interaction_order.pkl`. Supply the official `texts.zip`, ReMoGen's `single_person_texts/` directory, and the neutral SMPL-X model. [Inter-X](https://github.com/liangxuy/Inter-X) · [ReMoGen](https://github.com/4DVLab/ReMoGen) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

```bash
python scripts/data/prepare_pairs.py inter-x \
  --source data/upstream/Inter-X --interx-texts data/upstream/Inter-X/texts.zip \
  --remogen data/upstream/ReMoGen/single_person_texts --smplx data/upstream/models/SMPLX_NEUTRAL.npz \
  --output prepared/inter-x
```

Both participants remain in source order. The script assigns actor and reactor captions with the original interaction-order field and restores the shared floor height before conversion.

## LINGO

Use the official LINGO `dataset/` root with `human_orient.npy`, `human_pose.npy`, `transl_aligned.npy`, `start_idx.npy`, `end_idx.npy`, `text_aug.pkl`, `scene_name.pkl`, and `Scene/`. Supply the neutral SMPL-X model. [LINGO](https://github.com/mileret/lingo-release) · [ReMoGen](https://github.com/4DVLab/ReMoGen) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

```bash
python scripts/data/prepare_scene_repairs.py lingo --source data/upstream/LINGO/dataset \
  --smplx data/upstream/models/SMPLX_NEUTRAL.npz --output prepared/lingo
```

`records.jsonl` binds the actions to their original intervals, splits, scenes, and valid history. The script applies the patches, recomputes displacement and contact channels, and reads the original captions. It prepares the room occupancy and deterministic evaluation targets. The generation manifest contains 3,198 test actions and 1,600 validation actions. The evaluator manifest includes all retained validation actions.

## TRUMANS

Use the extracted `Data_release/` root with the native motion, scene, and object arrays. Keep `Scene/`, `Recordings_blend/`, `Object_all/Object_pose/`, and `Object_chairs/Object/` in their original locations. Use Blender 5.1.2 for the scene export and the male SMPL-X model for articulated joints. [TRUMANS](https://github.com/jnnan/trumans_utils) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

```bash
python scripts/data/export_trumans_scenes.py --source data/upstream/TRUMANS/Data_release \
  --output prepared/trumans-meshes
python scripts/data/prepare_scene_repairs.py trumans --source data/upstream/TRUMANS/Data_release \
  --scenes prepared/trumans-meshes --smplx data/upstream/models/SMPLX_MALE.npz \
  --output prepared/trumans
```

The script keeps the original 30 Hz clock. It applies repairs, attaches captions to annotated intervals, reconstructs object observations and goals, and prepares 461 held-out generation intervals. Inference uses the scene and object positions from the last observed prefix frame. The evaluator manifest pairs complete intervals with their six descriptions.

For both LINGO and TRUMANS, `repairs.npz` contains two arrays, `index` and `value`. Each patch field in `records.jsonl` specifies an offset and count into those arrays. Indices refer to the flattened `[T, 268]` pose array of the named interval. A count of zero uses the corresponding original pose values.

## SAMP

Use the original SAMP motion archive `pkl.zip` and the male SMPL-X model. The metadata binds six descriptions to each annotated interval and records the pelvis registration needed to align the original motions with the original furniture placement. For scene tasks, obtain the official Unity project and export the referenced furniture from its supplied scene files. The training and test selection follows TeSMo. [SAMP](https://samp.is.tue.mpg.de/) · [SAMP Unity project](https://github.com/mohamedhassanmus/SAMP) · [TeSMo](https://github.com/nv-tlabs/tesmo) · [SMPL-X](https://smpl-x.is.tue.mpg.de/)

```bash
python -m pip install UnityPy==1.25.0
python scripts/data/read_samp_scenes.py --source data/upstream/SAMP-unity --output prepared/samp-scenes.json
blender --background --python-exit-code 1 --python scripts/data/export_samp_scenes.py -- \
  --source data/upstream/SAMP-unity --bindings prepared/samp-scenes.json --output prepared/samp-meshes
python scripts/data/prepare_samp.py --source data/upstream/SAMP/pkl.zip \
  --smplx data/upstream/models/SMPLX_MALE.npz --scenes prepared/samp-meshes \
  --humanml-manifest prepared/hml/manifest.json --output prepared/samp
```

Use Blender 5.1.2 for the scene export. The script voxelizes the furniture in the motion's world frame and supplies the pelvis trajectory for each test segment. The 25 held-out segments each carry six captions, for 150 generation queries. The evaluator split uses only the original SAMP training recordings.
