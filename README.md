# DefectFill Re-implementation

A re-implementation of [DefectFill: Realistic Defect Generation with Inpainting Diffusion Model for Visual Inspection](https://arxiv.org/abs/2503.13985) (arXiv:2503.13985), written from the paper because no official code is available.
It fine-tunes Stable Diffusion 2 Inpainting with LoRA to learn one defect concept per defect type, then generates defects inside masked regions of normal images.

Follow the steps below to reproduce training, generation, and evaluation on MVTec AD.

## 0. Environment

Python 3.12 and PyTorch 2.7.1 built for CUDA 12.8 (requires [uv](https://docs.astral.sh/uv/)).

```bash
git clone https://github.com/binnnnary/DefectFill.git
cd DefectFill
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync                         # creates .venv from pyproject.toml + uv.lock
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv pip install scikit-learn     # needed for downstream evaluation
```

- If `UV_PROJECT_ENVIRONMENT` is set to another path in your shell, uv will overwrite that environment, so set it explicitly as above.
- All commands below use `.venv/bin/python`.
- The base model `sd2-community/stable-diffusion-2-inpainting` is downloaded from Hugging Face on the first run.

## 1. Dataset (MVTec AD)

Download and extract [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (e.g., to `~/Data/mvtec`).
Then build a split folder where each defect type uses **1/3 of the images for training and 2/3 for generation masks and testing** (symlinks only, so it takes almost no space).

```bash
.venv/bin/python scripts/prepare_mvtec_split.py --mvtec ~/Data/mvtec --out ~/Data/mvtec_split
```

```
~/Data/mvtec_split/<obj>/
├── train/good/            # normal images (generation backgrounds)
├── train/<type>/          # first 1/3 of defect images (training)
├── test/<type>/           # remaining 2/3 of defect images
└── ground_truth/<type>/   # all masks (the 2/3 not used for training become generation masks)
```

The split rule (first `len//3` images in file-name order) is the same as in the AnomalyDiffusion evaluation code, so training images never overlap with the evaluation test images.

## 2. Training

One defect type (paper settings: LoRA rank 8 / alpha 16, batch 4, 2,000 steps, loss weights 0.5 / 0.2 / 0.05):

```bash
.venv/bin/python train.py \
  --data_dir ~/Data/mvtec_split --data_layout flux_mvtec7 \
  --object_class hazelnut --defect_type crack \
  --output_dir outputs/flux_mvtec7/hazelnut/crack \
  --max_train_steps 2000 --save_steps 500 --seed 0
```

All 73 MVTec defect types (GPU 0; finished types are skipped; progress in `outputs/flux_mvtec7/summary.log`):

```bash
bash scripts/train_all_mvtec.sh 0 ~/Data/mvtec_split outputs/flux_mvtec7
```

Output: `outputs/flux_mvtec7/<obj>/<type>/checkpoints/checkpoint_final.pt` (about 28–45 min and 21 GB of GPU memory per type)

## 3. Generation

Masks not used for training (2/3) are applied to normal images. For each (image, mask) pair, 8 samples are generated and the one with the highest LPIPS inside the mask is kept (Low-Fidelity Selection).
The paper does not specify the CFG scale; after comparing values we use **guidance scale 3.0** (at 7.5, defects become over-saturated).

One defect type, 1,000 images:

```bash
.venv/bin/python inference.py \
  --checkpoint outputs/flux_mvtec7/hazelnut/crack/checkpoints/checkpoint_final.pt \
  --object_class hazelnut --defect_type crack \
  --data_dir ~/Data/mvtec_split --data_layout flux_mvtec7 --mask_split heldout \
  --output_dir outputs/generated/flux_mvtec7/hazelnut \
  --total_images 1000 --num_samples 8 --steps 50 --seed 0 --guidance_scale 3.0 --skip_existing
```

Several objects split across GPUs (each number in `GPUS` is one process):

```bash
DATA_DIR=~/Data/mvtec_split GS=3.0 GPUS="0 0 1 1" \
  bash scripts/generate_sharded.sh outputs/generated/flux_mvtec7 1000 bottle hazelnut zipper
```

Output: `outputs/generated/flux_mvtec7/<obj>/<type>/NNNN_generated.png`, `NNNN_mask.png`, `NNNN_original.png`

## 4. Evaluation

The evaluation scripts share these variables. `MVTEC` is the **original MVTec AD folder**, not the split folder.

```bash
export EVAL_PYTHON=$PWD/.venv/bin/python
export MVTEC=~/Data/mvtec
export GEN_ROOT=$PWD/outputs/generated/flux_mvtec7
```

### 4.1 Image quality: KID, IC-LPIPS

```bash
OUT=outputs/eval/quality bash scripts/eval_quality.sh 0 bottle hazelnut zipper
```

- KID is measured against all real defect images (`all`) and against real images excluding the training 1/3 (`heldout`, as in the paper).
- Output: `outputs/eval/quality/` (KID ×10³, IC-LPIPS)

### 4.2 Downstream: localization, classification

We use the AnomalyDiffusion evaluation code (`evaluation/anodiff/`), modified to use 1,000 images per defect type.
Localization uses a UNet (AUROC, AP, F1-max, PRO) and classification uses ResNet-34 (accuracy); the test set is the remaining 2/3 of MVTec test defect images.

```bash
# (a) Train on generated images only (AnomalyDiffusion protocol)
EVAL_ROOT=outputs/eval/downstream_gen bash scripts/eval_anodiff.sh 0 bottle hazelnut zipper

# (b) Train on generated images + real training defect images (the 1/3 split)
ANODIFF_DIR=$PWD/evaluation/anodiff_real \
LOC_EXTRA_ARGS="--max_per_class 1000 --gen_index random --loc_length 1000 --add_real_train" \
CLF_EXTRA_ARGS="--max_per_class 1000 --add_real_train" \
EVAL_ROOT=outputs/eval/downstream_real bash scripts/eval_anodiff.sh 0 bottle hazelnut zipper
```

Output: `<EVAL_ROOT>/localization_result.csv`, `<EVAL_ROOT>/classification_result.txt` (about 2 hours per object)

## 5. Results

Generated samples for different guidance scales and training steps (hazelnut/crack; rows: step 500 / 1000 / 2000; columns: original, gs 1 / 2 / 4 / 7.5).
From gs 4 upward the defects become over-saturated; gs 1–2 produce realistic cracks.

![CFG comparison, hazelnut](docs/reports/figures/noisy_generation/ckpt_hazelnut.png)

Guidance scale on bottle, 100 images per defect type (KID ×10³):

| Guidance scale | KID heldout ↓ | IC-LPIPS ↑ |
|---|---|---|
| 1.0 | 31.15 | 0.112 |
| **3.0** | **22.34** | 0.129 |
| 7.5 | 81.28 | 0.164 |
| Paper | 30.99 | 0.12 |

Average over 10 objects, gs 3.0, 1,000 images per defect type:

| Downstream training data | AUROC-P | AP-P | PRO | Classification acc. (%) |
|---|---|---|---|---|
| Generated only | 93.7 | 64.0 | 85.9 | 67.2 |
| Generated + real 1/3 | 98.5 | 81.4 | 95.3 | 85.0 |

The diagnosis of the over-saturation problem is in [docs/reports/noisy_generation_diagnosis.md](docs/reports/noisy_generation_diagnosis.md) (Korean).

## Notes

- The downstream evaluation code is copied and modified from [AnomalyDiffusion](https://github.com/sjtuplayer/anomalydiffusion).
- A coding agent (Claude Code) was used during development. Its working rules are in `CLAUDE.md` and the full log is in `docs/conversation_log.md`.
