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

Download and extract [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (e.g., to `~/Data/mvtec`). The original folder structure is used directly; no preprocessing is needed.

```
~/Data/mvtec/<obj>/
├── train/good/            # normal images (generation backgrounds)
├── test/<type>/           # defect images
└── ground_truth/<type>/   # defect masks (<name>_mask.png)
```

For each defect type, images are sorted by file name and split as in the paper:

- the **first `len//3`** image-mask pairs are used for **training**;
- the masks of the **remaining 2/3** are applied to normal images for **generation**, and those real images form the **test set** for evaluation.

The same split rule (`split_defect_files` in `data_loader.py`) is used by training, generation, KID / IC-LPIPS, and the AnomalyDiffusion downstream code, so training images never overlap with the evaluation test images.

## 2. Training

One defect type (paper settings: LoRA rank 8 / alpha 16, batch 4, 2,000 steps, loss weights 0.5 / 0.2 / 0.05):

```bash
.venv/bin/python train.py \
  --data_dir ~/Data/mvtec \
  --object_class hazelnut --defect_type crack \
  --output_dir outputs/ckpt/hazelnut/crack \
  --max_train_steps 2000 --save_steps 500 --seed 0
```

All defect types of one object (GPU 0):

```bash
OBJ=hazelnut
for t in $(ls ~/Data/mvtec/$OBJ/test | grep -v '^good$'); do
  [ -f outputs/ckpt/$OBJ/$t/checkpoints/checkpoint_final.pt ] && continue   # skip finished types
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --data_dir ~/Data/mvtec \
    --object_class $OBJ --defect_type $t --output_dir outputs/ckpt/$OBJ/$t \
    --max_train_steps 2000 --save_steps 500 --seed 0
done
```

Output: `outputs/ckpt/<obj>/<type>/checkpoints/checkpoint_final.pt` (about 28–45 min and 21 GB of GPU memory per type)

## 3. Generation

The held-out masks (2/3) are applied to normal images from `train/good`. For each (image, mask) pair, 8 samples are generated and the one with the highest LPIPS inside the mask is kept (Low-Fidelity Selection).
The paper does not specify the CFG scale; after comparing values we use **guidance scale 3.0** (at the diffusers default 7.5, defects become over-saturated). Pass it explicitly, since the `inference.py` default is 7.5.

One defect type, 1,000 images:

```bash
.venv/bin/python inference.py \
  --checkpoint outputs/ckpt/hazelnut/crack/checkpoints/checkpoint_final.pt \
  --object_class hazelnut --defect_type crack \
  --data_dir ~/Data/mvtec \
  --output_dir outputs/generated/hazelnut \
  --total_images 1000 --num_samples 8 --steps 50 --seed 0 --guidance_scale 3.0 --skip_existing
```

- `--skip_existing` resumes an interrupted run.
- To split one defect type across several GPUs, run the same command with `--num_shards N --shard_id k` (k = 0 … N-1) in N processes.

Output: `outputs/generated/<obj>/<type>/NNNN_generated.png`, `NNNN_mask.png`, `NNNN_original.png`

## 4. Evaluation

### 4.0 Convert the generated images to the evaluation format

The evaluation code (KID, IC-LPIPS, AnomalyDiffusion) reads `<root>/<obj>/<type>/{image,mask,ori}/NNNN.png`. Make symlinks:

```bash
OBJ=hazelnut
for d in outputs/generated/$OBJ/*/; do
  t=$(basename "$d"); out=outputs/eval_data/$OBJ/$t
  mkdir -p $out/image $out/mask $out/ori
  for f in "$d"*_generated.png; do
    n=$(basename "$f" _generated.png)
    ln -sf "$(realpath "$f")"                  $out/image/$n.png
    ln -sf "$(realpath "$d${n}_mask.png")"     $out/mask/$n.png
    ln -sf "$(realpath "$d${n}_original.png")" $out/ori/$n.png
  done
done
```

Only defect-type folders may exist under `outputs/eval_data/<obj>/` (the loaders treat every entry as a defect class).

### 4.1 Image quality: KID, IC-LPIPS

```bash
.venv/bin/python evaluation/cal_kid_edit.py --real_path ~/Data/mvtec \
  --generated_path outputs/eval_data --output_path outputs/eval/quality --category hazelnut --seed 0
.venv/bin/python evaluation/cal_ic_lpips.py --mvtec_path ~/Data/mvtec \
  --gen_path outputs/eval_data --output_path outputs/eval/quality --category hazelnut
```

- KID compares the generated images with the real **test** images only (each defect type without the training 1/3). Results are reported ×10³.
- IC-LPIPS clusters the generated images around the first 1/3 of the real images (as in the AnomalyDiffusion protocol) and averages the intra-cluster LPIPS.
- Output: logs in `outputs/eval/quality/`

### 4.2 Downstream: localization, classification

We use the AnomalyDiffusion evaluation code (`evaluation/anodiff/`), modified to use 1,000 images per defect type.
Localization uses a UNet with focal loss (AUROC, AP, F1-max, PRO) and classification uses ResNet-34 (accuracy); the test set is the remaining 2/3 of the MVTec test defect images.

```bash
OBJ=hazelnut; MVTEC=~/Data/mvtec
DATA=$PWD/outputs/eval_data; ROOT=$PWD/outputs/eval/downstream; PY=$PWD/.venv/bin/python
A=$PWD/evaluation/anodiff     # generated images only (paper protocol)
mkdir -p $ROOT && cd $ROOT    # test-localization.py writes results/ relative to the working directory

# localization (UNet, 200 epochs)
$PY $A/train-localization.py --generated_data_path $DATA --mvtec_path $MVTEC --sample_name $OBJ \
  --save_path checkpoints/localization --log_path logs --data_name defectfill \
  --max_per_class 1000 --gen_index random --loc_length 1000 --gpu_id 0 --bs 8 --epochs 200
$PY $A/test-localization.py --mvtec_path $MVTEC --sample_name $OBJ \
  --checkpoint_path checkpoints/localization/defectfill_none/bs_8 --gpu_id 0

# classification (ResNet-34, 30 epochs)
$PY $A/train-classification.py --generated_data_path $DATA --mvtec_path $MVTEC --sample_name $OBJ \
  --checkpoint_path checkpoints/classification --max_per_class 1000 --bs 8 --epochs 30
$PY $A/test-classification.py --generated_data_path $DATA --mvtec_path $MVTEC --sample_name $OBJ \
  --checkpoint_path checkpoints/classification/none --max_per_class 1000
cd -
```

- Localization results: `outputs/eval/downstream/results/checkpoints_localization_defectfill_none_bs_8/result.csv`. Classification accuracy is printed by `test-classification.py`.
- To also train on the real training defect images (the 1/3 split), use `A=$PWD/evaluation/anodiff_real` and add `--add_real_train` to the train-localization, train-classification, and test-classification commands (use a different `ROOT`).
- About 2 hours per object on one RTX A6000.

## 5. Results

Guidance scale on bottle, 100 images per defect type (KID ×10³, real test images only):

| Guidance scale | KID ↓ | IC-LPIPS ↑ |
|---|---|---|
| 1.0 | 31.15 | 0.112 |
| **3.0** | **22.34** | 0.129 |
| 7.5 | 81.28 | 0.164 |
| Paper | 30.99 | 0.12 |

Average over 10 objects (bottle, hazelnut, zipper, capsule, pill, toothbrush, carpet, leather, tile, wood), gs 3.0, 1,000 images per defect type:

| Downstream training data | AUROC-P | AP-P | PRO | Classification acc. (%) |
|---|---|---|---|---|
| Generated only (paper protocol) | 93.7 | 64.0 | 85.9 | 67.2 |
| Generated + real 1/3 | 98.5 | 81.4 | 95.3 | 85.0 |

## Notes

- The downstream evaluation code is copied and modified from [AnomalyDiffusion](https://github.com/sjtuplayer/anomalydiffusion).
- A coding agent (Claude Code) was used during development.
