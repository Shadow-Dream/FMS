# Future-driven Motion Streaming

The seven profiles in `configs/` share one entry point. The A³VAE, causal DFoT, spatial commands, and streaming update live in the shared model code. The profile selects timing, scene, or partner observations and sets the training schedule and inference parameters.

| Configuration | Observations |
| --- | --- |
| `hml` | Text and optional timed joint targets |
| `babel` | Timed instructions and optional spatial targets |
| `samp` | Scene, supplied pelvis trajectory, and predicted pose conditions |
| `lingo` | Scene, interaction goal, and instruction clock |
| `trumans` | Scene at initialization, interaction goal, and instruction clock |
| `interx` | Observed partner and generated participant's text |
| `interhuman` | Observed partner and interaction text |

## Checkpoints

Download the checkpoints from [FMS-CKPT](https://huggingface.co/Future-Driven-Motion-Streaming/FMS-CKPT) into `ckpt/` next to `code/` (or pass explicit `--weights`, `--codec`, and `--evaluator-weights`).

| Dataset | Generator | VAE | Auxiliary | Frozen TMR |
| --- | --- | --- | --- | --- |
| HumanML3D (`hml`) | `ckpt/hml/generator.safetensors` | `ckpt/hml/vae.safetensors` | — | `ckpt/hml/pos10tmr.safetensors` |
| BABEL (`babel`) | `ckpt/babel/generator.safetensors` | shares `ckpt/hml/vae.safetensors` | — | `ckpt/babel/tmr.safetensors` |
| LINGO (`lingo`) | `ckpt/lingo/generator.safetensors` | `ckpt/lingo/vae.safetensors` | — | `ckpt/lingo/tmr.safetensors` |
| TRUMANS (`trumans`) | `ckpt/trumans/generator.safetensors` | `ckpt/trumans/vae.safetensors` | — | `ckpt/trumans/tmr.safetensors` |
| SAMP (`samp`) | `ckpt/samp/generator.safetensors` | `ckpt/samp/vae.safetensors` | `ckpt/samp/base.safetensors`, `ckpt/samp/pose.safetensors` | `ckpt/samp/tmr.safetensors` |
| Inter-X (`interx`) | `ckpt/interx/generator.safetensors` | `ckpt/interx/vae.safetensors` | — | `ckpt/interx/tmr.safetensors` |
| InterHuman (`interhuman`) | `ckpt/interhuman/generator.safetensors` | `ckpt/interhuman/vae.safetensors` | — | `ckpt/interhuman/tmr.safetensors` |

Scene and partner adapters automatically load their pretrained base denoiser (`ckpt/hml/generator.safetensors`, or `ckpt/samp/base.safetensors` for SAMP).

The code loads pretrained text dependencies from their official sources.

| Used by | Official source |
| --- | --- |
| Generator training and inference | [Sentence-T5-large](https://huggingface.co/sentence-transformers/sentence-t5-large), including its tokenizer and dense projection |
| TMR training and evaluation for HumanML3D, BABEL, SAMP, LINGO, TRUMANS, and InterHuman | [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased) |
| TMR training and evaluation for Inter-X | Tokenizer and frozen token and position embeddings from [OpenAI CLIP ViT-L/14@336px](https://github.com/openai/CLIP) |
| Training caption filter for HumanML3D, SAMP, LINGO, and TRUMANS | [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2) |
| Training caption filter for InterHuman | [MPNet base v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) |

The pretrained model names are in [configs/text_encoders.json](configs/text_encoders.json).

## Installation

Use Python 3.12 with PyTorch (CUDA 12.8).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
fms --help
```

You can also run `python -m fms --help` directly from `code/` after installing `code/requirements.txt`.

## Run

Rebuild motion and task inputs from the original datasets. The preparation scripts write the manifests used by training, inference, and evaluation. [Dataset preparation](../scripts/data/README.md)

```sh
python -m fms prepare --config hml --manifest ../prepared/hml/manifest.json \
    --output ../prepared/hml-training --statistics
python -m fms train --config hml --manifest ../prepared/hml-training/manifest.json \
    --statistics ../prepared/hml-training/normalizer.safetensors --output ../runs/hml
python -m fms generate --config hml --manifest ../prepared/hml/manifest.json \
    --output ../predictions/hml-text --text-only
python -m fms evaluate --config hml --motions ../predictions/hml-text \
    --output ../outputs/hml-text.json
```

The keys under `training` name the phases. Running `train` with the default phase runs them in order. An individual phase can load its predecessor with `--initialize` and a fixed VAE with `--codec`. For split scene training, set `--spatial-epochs` to the number of epochs allocated to full-condition attention within the configured generator budget. Training writes model tensors for each completed phase. To fit the A³VAE statistics, add `--statistics` to `prepare` and supply the resulting tensors with `train --statistics`.

### BABEL denoiser training

The `timing` phase adapts the HumanML3D denoiser and instruction timing MLP. The `replay` and `paired_replay` phases use a fixed HumanML3D VAE. Every replay batch pairs one BABEL window with each HumanML3D interval. The loss averages the two domains' valid-frame means with Min-SNR weighting. The training configuration specifies the schedules.

Set `dataset` to `hml` or `babel` on each training record. A BABEL record supplies one timed action or two adjacent instructions. A switch window starts prediction at the second instruction. A paired window in the second phase starts five latents before that boundary and conditions every future query on the caption for its own interval. Supply `clock_start` and `duration_frames` when an instruction's original onset precedes the clipped window.

```sh
python -m fms train --config babel --manifest ../prepared/babel/manifest.json --output ../runs/babel
python -m fms generate --config babel --manifest ../prepared/babel/manifest.json \
    --weights ../runs/babel/paired_replay.safetensors --output ../predictions/babel
python -m fms evaluate --config babel --motions ../predictions/babel \
    --motion-references ../prepared/babel/motion_references.npz \
    --transitions ../prepared/babel/transition_references.npz
```

The `paired_replay` export averages the weights entering and leaving the second BABEL phase with coefficient 0.5. Use this export as the control denoiser.

### Actor–reactor training

Supply interaction descriptions in `captions` and per-person descriptions in `role_captions` in participant order. InterHuman training selects the reactor, then samples the interaction description and that reactor's description with equal probability when both are available. A missing individual description leaves the interaction caption as the condition. InterHuman generation uses the first interaction caption for both reactor directions. Inter-X generation uses the generated participant's individual description.

The reactor geometry objective decodes the predicted clean latents, fuses positions and displacements from the last executed frame, and supervises valid future frames. It combines position, displacement, bone length, foot contact, and actor-relative pose and joint distances. The geometry branch uses a shared diffusion level across the future and selects levels with a sufficient signal fraction.

For spatial adaptation, give `train --phase generator` a reactor via `--reference`. These weights initialize the trainable reactor unless `--initialize` supplies another starting point. The frozen reference receives the same noisy latents, caption, and actor visibility as the trainable reactor. Reaction retention matches its noise prediction on examples without spatial commands, weighting each valid token by its noise variance and frame coverage.

The generation command accepts separate `--weights`, `--codec`, and SAMP `--pose-weights`. Use `--text-only` for text conditioning and `--cold` for generation from empty history.

BABEL keeps up to one second of fixed history and predicts up to two seconds. It re-encodes and re-noises the unexecuted forecast at ordinary updates and at instruction changes. Each update commits up to three frames from the first latent. Both modes use five DDIM rounds and a CFG gain of 7.5. The latest history latent stays clean. Earlier history latents receive level 521 in text-only generation and level 201 in six-joint control.

In text-only generation, retained future latents begin at one of five levels from 301 to 801, ordered by distance into the future. The five rounds step from each latent's starting level to level 1 and then to the clean endpoint. Overlapping unexecuted motions blend with weights 0.75 for the earlier prediction and 0.25 for the current prediction. Displacements are then recomputed from the blended positions. In six-joint control, retained future latents follow the discrete DDIM ladder with a starting level of at least 401, and the refined future is retained. New future slots start from standard Gaussian noise at level 801 in both modes.

The six-joint control mode supplies all known targets in the next two seconds to denoising and latent refinement, including across instruction boundaries. Each target has a fixed time on the stream timeline. The evaluation supplies world-space XYZ targets for the pelvis, feet, head, and wrists at 10 Hz. The configured body template is used in latent refinement and in the pose fitting applied to the committed frames. To run the example on Linux, build the pose fitter with a C++ compiler and the Eigen headers.

```sh
c++ -std=c++17 -O3 -DNDEBUG -shared -fPIC $(pkg-config --cflags eigen3) \
    fms/motion/pose_projection.cpp -o fms/motion/libpose_projection.so
python -m fms generate --config babel --manifest ../prepared/babel/manifest.json --output ../predictions/babel
```

Use `--text-only` for timed text-only streaming, and add `--text-profile reweighted` to enable balanced text attention reweighting and latent temporal ensembling:

```sh
fms generate --config babel --manifest prepared/babel/manifest.json --cold --text-only \
    --text-profile reweighted --output predictions/babel-reweighted
```

## Interactive streaming

Run the terminal demo from `code/`. Enter a text instruction and its duration, then enter another instruction to continue from the executed motion and retained forecast. Submit an empty instruction to save the 30 Hz motion and prompt intervals.

```sh
PYTHONPATH=. python ../scripts/demo.py --bone-offsets ../prepared/babel/bone_offsets.npy \
    --output ../predictions/babel-demo.npz
```

## Motion and conditions

Each manifest row names a `motion` file, its `split`, and its `captions`. The `dataset` may be set on the manifest or on its records. Mixed training phases select rows by dataset. Optional `start`, `end`, and `history_start` refer to native 30 Hz frame indices and use half-open intervals.

A motion is a Global-268 `[T,268]` array or a paired `[T,2,268]` array in metric Y-up coordinates. Preprocessing also accepts archives with `positions` and `rotations` and an optional source `fps`. Rotations are matrices, with the root in world coordinates and the remaining joints relative to their parents. The prepared files retain both participants in one coordinate frame.

An `instructions` list provides consecutive `start`, `end`, and `text` intervals. Inter-X conditions generation on `role_captions` in participant order. Paired evaluation uses the first interaction caption for both directions. Optional `targets` give a frame, joint, position, and active axes. The dense `control` format uses arrays `values` and `mask` with the same channels as motion and optional two-component `heading` and `heading_mask` arrays. SAMP accepts a `pelvis_trajectory` of frame-position pairs including its terminal point.

Timed instructions can also provide `duration_frames` to preserve the source duration as a model condition when the command times are aligned to a shared clock. An optional integer `seed_offset` is added to `--seed` to determine each record's Gaussian draws by native update frame.

A `scene` archive stores Boolean `occupancy` and metric `bounds` in XYZ order. It can also include `world_to_grid`, `floor`, `boxes`, `object_points`, or `sdf`. The optional `goal` is supplied in world coordinates. Use `clock_start` to retain the instruction onset for a clipped interval. TRUMANS manifests include registered object tracks used to construct the scene at the last observed initialization frame. The preparation steps also provide the rest geometry for LINGO and TRUMANS and the body template for BABEL.

## Train a TMR evaluator

Use the original `train` and `val` splits with one manifest row per captioned motion interval. TMR accepts the prepared Global-268 files or metric Y-up `.npy` joint tracks shaped `[T,22,3]` or `[T,2,22,3]`. Use the source annotations for the half-open 30 Hz frame bounds. A paired row contains both participants in one world frame and an interaction caption. Supply all six descriptions per action for SAMP and TRUMANS in the same reference order.

```sh
python -m fms train-tmr --config hml --manifest ../prepared/hml/manifest.json --output ../runs/hml_tmr
python -m fms train-tmr --config samp --manifest ../prepared/samp/tmr_manifest.json --output ../runs/samp_tmr \
    --initialize ../runs/hml_tmr/evaluator.safetensors --decoder ../runs/hml_tmr/decoder.safetensors
python -m fms evaluate --config samp --motions predictions \
    --evaluator-weights runs/samp_tmr/evaluator.safetensors --output scores.json
```

Each profile in [configs/tmr](configs/tmr/) overrides the shared defaults. A JSON file can be passed directly to `--config`. Evaluator selection uses ground-truth intervals with fixed 32-candidate Euclidean retrieval and all remaining queries in the final group. The default validation minimum is two seconds. LINGO evaluator selection uses the original validation split of 1,810 actions, including its short actions. Generation scoring on LINGO uses the test actions of at least two seconds. The trainer writes the selected encoders and inference normalization tensors to `evaluator.safetensors`. Variational training saves the matching motion decoder separately as `decoder.safetensors` for later fine-tuning. The evaluator file is the one used for scoring.

| Profile | Training and selection |
| --- | --- |
| `hml` | Pos10TMR from scratch on XYZ. Select by validation R@3. |
| `lingo` | Fine-tune Pos10TMR from HumanML3D and retain its normalization. Crop the sampled 10 Hz FK positions. Use BF16 for the neural forward pass and FP32 for the loss. Select by validation R@3. |
| `samp` | Fine-tune Pos10TMR from HumanML3D. Fit SAMP normalization and fold the affine change into the motion input and decoder output. Select by mean R@1/2/3 over six caption passes. |
| `trumans` | Train Pos10TMR from scratch on full reannotated intervals. Select by mean R@1/2/3 over six caption passes. |
| `interhuman` | Train a variational paired TMR with 264 joint-position and displacement features. Select by validation R@1. |
| `interx` | Train paired InterCLIP with the same 264 motion features and symmetric contrastive loss. Select by validation R@1 through epoch 500 on the 3,000-epoch cosine schedule. |

Variational fine-tuning uses the decoder that matches the initializing evaluator. Supply it with `--decoder` or keep `decoder.safetensors` beside the initializing evaluator. Paired motion displacements are computed between adjacent 10 Hz positions and expressed in meters per frame. The last displacement is zero. InterHuman fits the normalizer with both participant orders and floors each participant on the native parent before sampling. When the file contains an extra parent endpoint used for floor fitting, set `end` to the index of that endpoint.

For LINGO, Global-268 inputs are decoded by forward kinematics with the LINGO rest geometry. If you supply joint tracks, use the same articulated positions.

### BABEL representation alignment

Use the manifest from `prepare_babel_evaluator.py`. It pairs 30 Hz tracks of each training interval with the synchronized native positions. BABEL tracks share the HumanML3D reference body.

```sh
python -m fms train-tmr --config babel_alignment --manifest ../prepared/babel-tmr/manifest.json \
    --output ../runs/babel_alignment
python -m fms train-tmr --config babel_short --manifest ../prepared/babel-tmr/manifest.json \
    --output ../runs/babel_short --initialize ../runs/babel_alignment/evaluator.safetensors
python -m fms train-tmr --config babel --manifest ../prepared/babel-tmr/manifest.json \
    --output ../runs/babel_tmr --initialize ../runs/babel_short/evaluator.safetensors
```

The phases align HML views for 1,000 epochs, include three-second HML windows for 500 epochs, and mix HML and BABEL for 1,500 epochs. Each update regresses both representations to the mean of their embeddings from the same frozen HumanML3D teacher. Only the student motion encoder is fitted. By default all phases use `ckpt/hml/pos10tmr.safetensors`. To use another HML evaluator, pass it as `--teacher` in all three phases and as `--initialize` for the first phase.

## Evaluation

Use `--motions` for outputs from `generate`. Use `--tracks` for joint trajectory sets with an `attribute.json` descriptor and fixed reference features. Both paths encode generated motions with the frozen TMR.

HumanML3D's fixed-duration configuration generates ten new seconds after the observed second. Its default quality and alignment scores use the ten new seconds. The additional `reference_length` retrieval view includes the observed second and the generated motion up to the reference endpoint, capped at ten seconds total. Use `generate --valid-length` to end generation at the reference endpoint under that cap. Spatial errors use the supplied targets at their valid times.

For FID and R-precision, the frozen evaluator encodes valid motion at 10 Hz. Use `--view full` to include the observed prefix in the prediction view, or `--view suffix` to use the continuation. Generate and score cold-start and observed-prefix motions separately. The final retrieval group uses distinct candidates to complete its pool and scores only its valid queries.

For SAMP spatial control, the evaluator compares generated and reference pelvis XYZ at every valid native frame of the continuation. Generation uses the supplied 10 Hz trajectory as a condition.

SAMP spatial control evaluation pools valid 30 Hz continuation-frame errors across the 150 caption queries and reports their arithmetic mean and 95th percentile in millimeters.

```sh
python -m fms evaluate --config samp --tracks path/to/samp/tracks
```

BABEL scoring with `--motions` accepts held-out continuous reference motions through `--motion-references` and three-second windows through `--transitions`. Each archive contains a padded `motion` array and the native-frame `lengths`.

BABEL `--tracks` scoring uses `fps` in `attribute.json` and a common 60 Hz annotation clock. The evaluator samples actions, three-second transitions, and ten-second motion windows at 10 Hz.

For a separate compatible TMR, pass `--evaluator-weights`. Paired evaluation can also receive frozen embeddings through `--embeddings`. The archive contains prediction basenames in `motions`, valid 10 Hz `lengths`, the scalar scoring `view`, and aligned `text`, `generated`, and `reference` embedding rows. The Python entry point also accepts a frozen encoder providing `motion(sequences)` and `text(captions)`.


## Code layout

| Module | Responsibility |
| --- | --- |
| `fms.manifests`, `fms.training`, `fms.checkpoints` | Input data, training phases, and model assembly |
| `fms.motion` | Global-268 features, window alignment, and the 22-joint skeleton |
| `fms.a3vae` | Alignment-Augmented Absolute-Coordinate VAE, attention masks, and reconstruction loss |
| `fms.dfot` | Controllable Diffusion Forcing Transformer, spatial controls, and token-wise DDIM |
| `fms.adaptation` | Low-rank transfer, scene conditioning, and actor–reactor conditioning |
| `fms.streaming`, `fms.future_control_tto` | Closed-loop execution and future-driven control refinement |
| `fms.tmr` | TMR encoders, input features, and training objectives |
| `fms.evaluation` | Frozen evaluator interface and metrics for single, streamed, and paired motion |

The Python entry points are `fms.streaming.generate`, `fms.training.train`, `fms.tmr.training.train`, `fms.evaluation.evaluate`, and `fms.evaluation.tracks.evaluate_tracks`. Import the frozen evaluator from `fms.evaluation` and the generation model factories from `fms.checkpoints`.

Transformers supplies the frozen language models, Sentence Transformers supplies the training caption filters, and OpenAI CLIP supplies Inter-X text tokens and frozen embeddings. Diffusers supplies the scaled-linear DDIM coefficients and scene attention primitives. The DFoT sampler advances each token through its own sequence of levels, with a clean endpoint at level `-1`. The eager PyTorch implementation is the default for reproducible generation. On CUDA, pass
`--cuda-replay` to warm fixed-shape inference graphs and fold frozen LoRA weights once.
