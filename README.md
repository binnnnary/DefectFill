# DefectFill Re-implementation

[DefectFill: Realistic Defect Generation with Inpainting Diffusion Model for Visual Inspection](https://arxiv.org/abs/2503.13985) (arXiv:2503.13985)을 공식 코드 없이 논문 기준으로 다시 구현한 저장소입니다.
Stable Diffusion 2 Inpainting에 LoRA를 붙여 결함 종류마다 결함 개념을 학습하고, 정상 이미지의 마스크 영역에 결함을 생성합니다.

아래 순서대로 실행하면 MVTec AD에서 학습, 생성, 평가를 재현할 수 있습니다.

## 0. 환경 설정

Python 3.12, CUDA 12.8 빌드의 PyTorch 2.7.1을 사용합니다 ([uv](https://docs.astral.sh/uv/) 필요).

```bash
git clone https://github.com/binnnnary/DefectFill.git
cd DefectFill
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync      # .venv 생성 (pyproject.toml + uv.lock)
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv pip install scikit-learn   # 다운스트림 평가용
```

- `UV_PROJECT_ENVIRONMENT`가 다른 경로로 설정되어 있으면 그 환경을 덮어쓰므로, 위처럼 경로를 명시하세요.
- 아래 명령은 모두 `.venv/bin/python`을 사용합니다.
- 기본 모델 `sd2-community/stable-diffusion-2-inpainting`은 첫 실행 때 Hugging Face에서 자동으로 받습니다.

## 1. 데이터셋 준비 (MVTec AD)

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)를 받아 압축을 풉니다 (예: `~/Data/mvtec`).
그다음 결함 종류마다 **1/3은 학습용, 2/3은 생성 마스크·테스트용**으로 나눈 폴더를 만듭니다 (symlink라 용량을 거의 쓰지 않습니다).

```bash
.venv/bin/python scripts/prepare_mvtec_split.py --mvtec ~/Data/mvtec --out ~/Data/mvtec_split
```

```
~/Data/mvtec_split/<obj>/
├── train/good/            # 정상 이미지 (생성 배경)
├── train/<type>/          # 결함 이미지 앞 1/3 (학습)
├── test/<type>/           # 결함 이미지 나머지 2/3
└── ground_truth/<type>/   # 전체 마스크 (학습에 안 쓴 2/3가 생성 마스크)
```

split 규칙(파일 이름순 앞 `len//3`장)은 AnomalyDiffusion 평가 코드와 같아서, 학습 이미지와 평가 테스트 이미지가 겹치지 않습니다.

## 2. 학습

결함 종류 하나 (논문 설정: LoRA rank 8 / alpha 16, batch 4, 2000 step, loss 가중치 0.5 / 0.2 / 0.05):

```bash
.venv/bin/python train.py \
  --data_dir ~/Data/mvtec_split --data_layout flux_mvtec7 \
  --object_class hazelnut --defect_type crack \
  --output_dir outputs/flux_mvtec7/hazelnut/crack \
  --max_train_steps 2000 --save_steps 500 --seed 0
```

MVTec 전체 73개 결함 종류 (GPU 0, 끝난 종류는 건너뜀, 진행 상황은 `outputs/flux_mvtec7/summary.log`):

```bash
bash scripts/train_all_mvtec.sh 0 ~/Data/mvtec_split outputs/flux_mvtec7
```

결과: `outputs/flux_mvtec7/<obj>/<type>/checkpoints/checkpoint_final.pt` (종류당 약 28~45분, 약 21GB GPU 메모리)

## 3. 생성

학습에 쓰지 않은 2/3 마스크를 정상 이미지에 적용해 생성합니다. 같은 (이미지, 마스크)에서 8장을 만들고 마스크 안 LPIPS가 가장 높은 것을 고릅니다 (Low-Fidelity Selection).
논문에 CFG 값이 없어서 비교 실험 후 **guidance scale 3.0**을 씁니다 (7.5에서는 결함이 과포화됨).

결함 종류 하나, 1000장:

```bash
.venv/bin/python inference.py \
  --checkpoint outputs/flux_mvtec7/hazelnut/crack/checkpoints/checkpoint_final.pt \
  --object_class hazelnut --defect_type crack \
  --data_dir ~/Data/mvtec_split --data_layout flux_mvtec7 --mask_split heldout \
  --output_dir outputs/generated/flux_mvtec7/hazelnut \
  --total_images 1000 --num_samples 8 --steps 50 --seed 0 --guidance_scale 3.0 --skip_existing
```

여러 객체를 여러 GPU로 나눠 생성 (`GPUS`의 숫자 하나가 프로세스 하나):

```bash
DATA_DIR=~/Data/mvtec_split GS=3.0 GPUS="0 0 1 1" \
  bash scripts/generate_sharded.sh outputs/generated/flux_mvtec7 1000 bottle hazelnut zipper
```

결과: `outputs/generated/flux_mvtec7/<obj>/<type>/NNNN_generated.png`, `NNNN_mask.png`, `NNNN_original.png`

## 4. 평가

평가 스크립트는 공통으로 아래 환경변수를 씁니다. `MVTEC`은 split 폴더가 아니라 **MVTec 원본**입니다.

```bash
export EVAL_PYTHON=$PWD/.venv/bin/python
export MVTEC=~/Data/mvtec
export GEN_ROOT=$PWD/outputs/generated/flux_mvtec7
```

### 4.1 이미지 품질: KID, IC-LPIPS

```bash
OUT=outputs/eval/quality bash scripts/eval_quality.sh 0 bottle hazelnut zipper
```

- KID는 실제 결함 이미지 전체(`all`)와 학습에 쓴 1/3을 뺀 이미지(`heldout`, 논문 기준) 두 가지로 측정합니다.
- 결과: `outputs/eval/quality/` (KID ×10³, IC-LPIPS)

### 4.2 다운스트림: localization, classification

AnomalyDiffusion 평가 코드(`evaluation/anodiff/`)를 결함 종류당 1000장을 쓰도록 수정해 사용합니다.
localization은 UNet(AUROC, AP, F1-max, PRO), classification은 ResNet-34(accuracy)이고, 테스트는 MVTec test 결함 이미지의 2/3입니다.

```bash
# (a) 생성 이미지만으로 학습 (AnomalyDiffusion 방식)
EVAL_ROOT=outputs/eval/downstream_gen bash scripts/eval_anodiff.sh 0 bottle hazelnut zipper

# (b) 생성 이미지 + 실제 학습 결함 이미지(1/3)로 학습
ANODIFF_DIR=$PWD/evaluation/anodiff_real \
LOC_EXTRA_ARGS="--max_per_class 1000 --gen_index random --loc_length 1000 --add_real_train" \
CLF_EXTRA_ARGS="--max_per_class 1000 --add_real_train" \
EVAL_ROOT=outputs/eval/downstream_real bash scripts/eval_anodiff.sh 0 bottle hazelnut zipper
```

결과: `<EVAL_ROOT>/localization_result.csv`, `<EVAL_ROOT>/classification_result.txt` (객체당 약 2시간)

## 5. 결과

guidance scale과 학습 step에 따른 생성 결과입니다 (hazelnut/crack, 행: step 500 / 1000 / 2000, 열: 원본, gs 1 / 2 / 4 / 7.5).
gs 4 이상에서는 결함이 과포화되고, gs 1~2에서는 사실적인 크랙이 생깁니다.

![CFG comparison, hazelnut](docs/reports/figures/noisy_generation/ckpt_hazelnut.png)

bottle, 결함 종류당 100장 기준 guidance scale 비교 (KID ×10³):

| guidance scale | KID heldout ↓ | IC-LPIPS ↑ |
|---|---|---|
| 1.0 | 31.15 | 0.112 |
| **3.0** | **22.34** | 0.129 |
| 7.5 | 81.28 | 0.164 |
| 논문 | 30.99 | 0.12 |

10개 객체 평균, gs 3.0, 결함 종류당 1000장:

| 다운스트림 학습 데이터 | AUROC-P | AP-P | PRO | 분류 정확도 (%) |
|---|---|---|---|---|
| 생성 이미지만 | 93.7 | 64.0 | 85.9 | 67.2 |
| 생성 + 실제 1/3 | 98.5 | 81.4 | 95.3 | 85.0 |

원인 분석 과정은 [docs/reports/noisy_generation_diagnosis.md](docs/reports/noisy_generation_diagnosis.md)에 있습니다.

## 참고

- 이 구현은 [axelsig1/DefectFill](https://github.com/axelsig1/DefectFill)의 비공식 초안 코드에서 시작해 논문 기준으로 다시 작성했습니다. 초안 원본은 `backup/draft_v0/`에 있습니다.
- 다운스트림 평가 코드는 [AnomalyDiffusion](https://github.com/sjtuplayer/anomalydiffusion)의 평가 코드를 복사해 수정했습니다.
- 개발 과정에서 coding agent(Claude Code)를 사용했습니다. 작업 규칙은 `CLAUDE.md`, 작업 기록은 `docs/conversation_log.md`에 있습니다.
