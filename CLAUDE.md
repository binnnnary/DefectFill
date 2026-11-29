# CLAUDE.md

이 파일은 이 저장소에서 작업하는 Claude Code를 위한 가이드입니다.

## 프로젝트 목표

**DefectFill** 논문(`DefectFill.pdf`, arXiv:2503.13985, *DefectFill: Realistic Defect Generation with Inpainting Diffusion Model for Visual Inspection*)을 재구현하는 것이 목표입니다.

- 현재 저장소의 코드(`train.py`, `model.py`, `data_loader.py`, `inference.py`, `evaluate.py`, `utils.py`, `visualize_results.py`)는 **초안**입니다.
- 사용자가 논문의 implementation details를 바탕으로 **처음부터 직접 다시 작성**합니다. 기존 코드는 **참고용**으로만 사용합니다.
- Claude의 역할은 사용자의 재구현을 돕는 것입니다. 기존 초안 코드가 논문과 다르게 구현된 부분이 있으면 그대로 따르지 말고 논문 기준으로 지적합니다.

## 작업 규칙 (반드시 준수)

1. **언어**: 모든 대답과 대화는 무조건 **한국어**로 진행합니다. (코드, 식별자, 커맨드, 논문 용어 원문은 영어 그대로 사용 가능)
2. **Git 관리**: 프로젝트는 git으로 관리합니다. 의미 있는 작업 단위마다 커밋할 수 있도록 변경 사항을 정리하고, 커밋 메시지는 변경 내용을 명확히 기술합니다. 커밋/푸시는 사용자가 요청할 때 수행합니다.
3. **삭제 최소화**: 코드는 **최대한 삭제 없이 수정하는 방향**으로 변경합니다.
   - 기존 코드를 지우기보다 수정·확장합니다.
   - 대체가 불가피하면 기존 구현을 주석 처리하거나 별도 함수/옵션으로 남겨두는 방식을 우선 고려합니다.
   - 대량 삭제가 필요하다고 판단되면 먼저 사용자에게 확인합니다.
4. **대화 기록**: Claude와 사용자가 나눈 대화를 **모두** Markdown 파일 `docs/conversation_log.md`에 기록합니다.
   - 매 응답마다(응답을 마치기 전에) 해당 턴을 파일 끝의 `<!-- === LOG END === -->` 마커 바로 위에 추가합니다.
   - 각 턴은 `## Turn N (날짜)` 헤더 아래 `### 사용자`(메시지 원문을 `>` 인용으로)와 `### Claude`(답변 내용, 수행한 작업과 변경한 파일 포함)로 기록하고, 턴 사이는 `---`로 구분합니다.
   - 코드/커맨드는 인라인 코드 또는 코드 블록으로 작성합니다.

## 논문 Implementation Details (재구현 기준)

### 기본 설정
| 항목 | 값 |
|---|---|
| Base model | Stable Diffusion 2 Inpainting |
| 파인튜닝 대상 | text encoder와 UNet의 attention layer **projection matrices**만 LoRA로 학습 |
| LoRA | rank 8, scaling factor(alpha) 16, dropout 0.1 |
| Learning rate | UNet `2e-4`, text encoder `4e-5` |
| Warmup | 처음 100 step 동안 0 → 지정 LR로 linear 증가 |
| Batch size | 4 |
| Training steps | 2000 |
| [V*] 토큰 | `sks` |
| Augmentation | 이미지 I와 마스크 M을 함께 ×[1.0, 1.125] 랜덤 resize 후 원래 크기로 random crop |
| 랜덤 마스크 M_rand | 박스 30개, 한 변 길이는 이미지 크기의 3%~25%에서 랜덤 |
| Inference scheduler | DDIM, 50 denoising steps |

### 학습 (Sec. 3.2)
- 프롬프트: `P_def = "A photo of [V*]"`, `P_obj = "A [Object] with [V*]"` (예: "A hazelnut with sks")
- Timestep t ~ p(t), noise ε, x_t는 **L_def와 L_obj가 동일한 ε, t, x_t를 공유**합니다.
- **Defect loss**: `B_def = (1 − M) ⊙ I`, `b_def = E(B_def)`, `x_t^def = concat(x_t, b_def, M)`
  `L_def = E[ ‖M ⊙ (ε − ε_θ(x_t^def, t, c^def))‖² ]`
- **Object loss**: `B_rand = (1 − M_rand) ⊙ I`, `x_t^obj = concat(x_t, b_rand, M_rand)`
  `M' = M + α·(1 − M)`, **α = 0.3**
  `L_obj = E[ ‖M' ⊙ (ε − ε_θ(x_t^obj, t, c^obj))‖² ]`
- **Attention loss**: L_obj forward pass의 cross-attention map 사용. **UNet decoder layer의 map만** 사용하고, 각 map을 latent 크기로 resize한 뒤 [V*] 토큰에 대해 평균하여 A_t를 얻음.
  `L_attn = E[ ‖A_t^[V*] − M‖² ]`
- **총 loss**: `L = 0.5·L_def + 0.2·L_obj + 0.05·L_attn`

### 생성 (Sec. 3.3)
- 입력: 결함 없는 이미지 I와 결함을 넣을 마스크 M
- 매 inference step마다 마스크 바깥 영역의 latent를 Eq.(1)로 diffuse한 정상 이미지 latent로 교체 (배경 보존)
- **Low-Fidelity Selection (LFS)**: 같은 (I, M)에 대해 8개 샘플 생성 → 마스크 영역 내 LPIPS가 **가장 높은**(가장 덜 복원된) 샘플 선택

### 실험 설정 (Sec. 4)
- 데이터셋: MVTec AD. 각 결함 카테고리의 image-mask 쌍 중 **1/3로 학습**, 나머지 **2/3의 마스크**를 정상 이미지에 적용해 생성
- 평가 지표: 생성 품질 KID, 다양성 IC-LPIPS. 다운스트림은 classification accuracy, AUROC, AP, F1-max, PRO
- 다운스트림: 분류는 ResNet, localization은 UNet + focal loss

## 저장소 구조

```
DefectFill.pdf          # 원 논문 (재구현 기준 문서)
CLAUDE.md               # 이 파일
docs/conversation_log.md   # Claude와의 대화 기록 (Markdown)
backup/draft_v0/        # 원본 초안 코드 백업 (수정 금지)
train.py                # [논문 반영 수정본] 학습 스크립트
model.py                # [논문 반영 수정본] DefectFillModel, AttentionStoreProcessor
data_loader.py          # [논문 반영 수정본] MVTecDefectDataset, split_defect_files
inference.py            # [논문 반영 수정본] 생성 + LFS
evaluate.py             # [논문 반영 수정본] KID, IC-LPIPS(clustered) 평가
utils.py                # [초안 그대로] 체크포인트, masked LPIPS
visualize_results.py    # [초안 그대로] 결과 시각화
MVTec2/                 # 데이터 (concrete, hazelnut)
  <object>/train/defective/<defect>/, train/defective_masks/<defect>/, test/good/
step_200/, triplet_results/  # 초안 코드의 생성 결과물
```

## 실행 환경 (uv)
- 프로젝트 전용 환경: `DefectFill/.venv` (`pyproject.toml` + `uv.lock`, Python 3.12, torch 2.7.1+cu128 — Blackwell GPU용 CUDA 12.8 빌드)
- **주의**: `~/.bashrc`에 `UV_PROJECT_ENVIRONMENT=$HOME/.venv_anomaly_editor`가 설정되어 있어, 그냥 `uv sync`/`uv run`을 하면 **다른 프로젝트 환경을 덮어씀**. 반드시 경로를 명시:
  ```bash
  UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync
  UV_PROJECT_ENVIRONMENT=$PWD/.venv uv add <패키지>
  ```
- 실행은 `.venv/bin/python train.py ...` 처럼 venv의 python을 직접 사용

## 데이터 / 학습
- 학습 데이터: `~/Data/FLUX_mvtec7/` (`--data_layout flux_mvtec7`)
  - `<obj>/train/<type>/`: 이미 1/3로 split된 학습용 결함 이미지, `<obj>/train/good/`: 정상 이미지
  - `<obj>/ground_truth/<type>/<name>_mask.png`: 전체 결함 마스크 (학습 이미지에 없는 것 = 생성용 2/3)
  - 15개 객체, 73개 결함 카테고리
- 전체 학습: `bash scripts/train_all_mvtec.sh <GPU_ID>` → `outputs/flux_mvtec7/<obj>/<type>/` (완료된 카테고리는 건너뜀, 진행 상황은 `outputs/flux_mvtec7/summary.log`)

## 코드 수정 표기 규칙
- 논문에 맞춰 바꾼 부분은 `# [논문 반영]` 주석, 대체된 초안 코드는 삭제하지 않고 `# [초안]` 주석으로 남깁니다.
- 초안 동작은 가능한 한 옵션으로 남겨둡니다 (예: `--use_new_token`, `--smart_crop`, `--mask_split all`, `--train_ratio 1.0`, `--ic_lpips_mode pairwise`).
- 학습과 생성의 `--train_ratio`, `--split_seed`, `--placeholder_token`은 반드시 같은 값을 사용합니다.

## 참고 사항
- 초안 코드에는 논문에 없는 추가 기능(smart crop, mask dilation 등)이 들어 있습니다. 재구현 시 논문 기준 기능과 추가 기능을 구분해서 다룹니다.
- 기존 README는 논문을 CVPR 2024로 표기하고 있으나, PDF 기준 arXiv:2503.13985 (2025)입니다.
- 의존성: `requirements.txt` (torch, diffusers, transformers, peft, lpips, albumentations 등)
