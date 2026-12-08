<h1 align="center">Motion Streaming Needs Less History</h1>

<p align="center">
  <strong>A Future-Driven Model for Real-Time Responsive Human Motion and Interaction Generation</strong>
</p>

<p align="center">
  Yingzhao Jian · Yize Gu · Hehe Fan<br>
  <sub>College of Artificial Intelligence, Zhejiang University</sub>
</p>

<p align="center">
  <a href="https://shadow-dream.github.io/FMS/"><img src="https://img.shields.io/badge/Project-Page-blue?style=flat&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://shadow-dream.github.io/FMS/website/arxiv.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat&logo=adobeacrobatreader&logoColor=white" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/Future-Driven-Motion-Streaming/FMS-DATA"><img src="https://img.shields.io/badge/Dataset-HuggingFace-FFD21E?style=flat&logo=huggingface&logoColor=black" alt="Dataset"></a>
  <a href="https://huggingface.co/Future-Driven-Motion-Streaming/FMS-CKPT"><img src="https://img.shields.io/badge/Checkpoints-HuggingFace-FFD21E?style=flat&logo=huggingface&logoColor=black" alt="Checkpoints"></a>
</p>

<p align="center">
  <a href="https://shadow-dream.github.io/FMS/">
    <img src="website/assets/figures/teaser.png" width="900" alt="FMS motion generation, spatial control, and human interaction">
  </a>
</p>

## 👋 Introduction

**Future-Driven Motion Streaming (FMS)** generates continuous, real-time responsive human motion and interactions from changing text instructions, spatial targets, and scene or partner observations. Built on an Alignment-Augmented Absolute-Coordinate VAE (**A³VAE**), a controllable causal Diffusion Forcing Transformer (**DFoT**), future-driven control **TTO**, and Transfer VAE Training (**TVT**), FMS executes a leading chunk of its prediction at each streaming update and retains the unexecuted future trajectory for iterative refinement.

This repository provides unified data preparation, training, inference, and evaluation across all seven datasets: **HumanML3D**, **BABEL**, **LINGO**, **TRUMANS**, **SAMP**, **Inter-X**, and **InterHuman**.

## 📂 Structure

- `code/`: Unified `fms` Python package (`A³VAE`, controllable causal `DFoT`, scene & actor–reactor adapters, streaming engine, future-driven control TTO, and `Pos10TMR` training/evaluation) and per-dataset configs under `code/configs/`. See [code/README.md](code/README.md).
- `data/`: Cooked directory layouts, manifest schemas, and synthetic smoke-test examples for all seven datasets. See [data/README.md](data/README.md).
- `scripts/data/`: Local dataset reconstruction and preprocessing pipelines from upstream datasets and `FMS-DATA`. See [scripts/data/README.md](scripts/data/README.md).
- `scripts/demo.py`: Interactive terminal streaming demo.
- `website/`: Project page assets.

## ⚙️ Installation

Use Python 3.12 with PyTorch (CUDA 12.8):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
fms --help
```

Pretrained text encoders (`sentence-t5-large`, `distilbert-base-uncased`, `paraphrase-MiniLM-L6-v2`, `all-mpnet-base-v2`, and OpenAI CLIP ViT-L/14@336px for Inter-X) are loaded from their official sources on first use.

## 📦 Data & Checkpoints

Download the checkpoints into `ckpt/` and dataset extensions into `data/fms-data/`:

```bash
hf download Future-Driven-Motion-Streaming/FMS-CKPT --local-dir .
hf download Future-Driven-Motion-Streaming/FMS-DATA --repo-type dataset --local-dir data/fms-data
```

| Dataset | Config | Observations & Controls | Checkpoints (`ckpt/<dataset>/`) |
| --- | --- | --- | --- |
| HumanML3D | `hml` | Text and optional timed joint targets | `generator`, `vae`, `pos10tmr` |
| BABEL | `babel` | Timed instruction streams and optional 6-joint targets | `generator`, `tmr` (shares `hml/vae`) |
| LINGO | `lingo` | Static scene occupancy, goal, spatial targets, clock | `generator`, `vae`, `tmr` |
| TRUMANS | `trumans` | Dynamic scene & object occupancy, goal, spatial targets, clock | `generator`, `vae`, `tmr` |
| SAMP | `samp` | Scene occupancy, pelvis trajectory, pose predictor | `generator`, `vae`, `base`, `pose`, `tmr` |
| Inter-X | `interx` | Past partner motion and individual participant text | `generator`, `vae`, `tmr` |
| InterHuman | `interhuman` | Past partner motion and interaction text | `generator`, `vae`, `tmr` |

To rebuild the full cooked datasets locally, follow [scripts/data/README.md](scripts/data/README.md). To inspect cooked file formats or run quick smoke tests without downloading upstream data, see [data/README.md](data/README.md).

## 🚀 Usage

### Single-Prompt Inference

```bash
fms infer --config hml --prompt "A person takes two steps forward and waves." \
  --seconds 6 --device cuda --output outputs/wave.npy
```

The output is a 30 Hz Global-268 NumPy array of shape `[T, 268]`. Pass `--prefix path/to/history.npy` to continue from observed motion.

<details>
<summary><strong>Spatial control targets JSON</strong></summary>

Pass `--targets path/to/targets.json` to specify joint constraints at target 30 Hz frames (SMPL 22-joint indices, meters, Y-up):

```json
[
  {"frame": 60, "joint": 0, "position": [0.0, 0.9, 1.2], "axes": [0, 2]}
]
```

Omit `"axes"` for 3D XYZ constraints, or include `"heading": [x, z]` for root orientation.

</details>

### Training, Generation & Evaluation

All seven datasets share the same CLI (`prepare`, `train`, `generate`, `evaluate`, `train-tmr`, `infer`):

```bash
# Train A³VAE + DFoT (or TVT adapters for interaction datasets)
fms train --config hml --manifest prepared/hml/manifest.json \
  --statistics prepared/hml/normalizer.safetensors --output runs/hml --device cuda

# Closed-loop streaming generation
fms generate --config hml --manifest prepared/hml/manifest.json \
  --split test --text-only --output predictions/hml-text --device cuda

# Evaluation with frozen Pos10TMR
fms evaluate --config hml --manifest prepared/hml/manifest.json \
  --motions predictions/hml-text --output outputs/hml-text.json --device cuda
```

For BABEL text-only streaming with attention reweighting:

```bash
fms generate --config babel --manifest prepared/babel/manifest.json \
  --cold --text-only --text-profile reweighted --output predictions/babel-text --device cuda
```

Full training, evaluation, pose-projection build, and interactive demo instructions for all seven datasets are documented in [code/README.md](code/README.md).

## 📝 Citation

If our work or code is helpful to your research, please cite:

```bibtex
@misc{jian2026fms,
  title  = {Motion Streaming Needs Less History: A Future-Driven Model for Real-Time Responsive Human Motion and Interaction Generation},
  author = {Jian, Yingzhao and Gu, Yize and Fan, Hehe},
  year   = {2026},
  url    = {https://shadow-dream.github.io/FMS/website/arxiv.pdf}
}
```
