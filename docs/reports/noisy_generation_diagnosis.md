# 생성 결과 noisy 원인 분석 기록

- 작성일: 2026-12-07
- 대상: DefectFill 재구현(`paper-alignment` 브랜치 → `main`)으로 학습한 FLUX_mvtec7 checkpoint와 그 생성 결과
- 관련 대화: `docs/conversation_log.md` Turn 26~28
- 그림: `docs/reports/figures/noisy_generation/`
- 진단 스크립트: `docs/reports/scripts/diag_gen.py`, `docs/reports/scripts/diag_ckpt.py`

## 1. 증상

종류별 1000장 생성(bottle, hazelnut, zipper) 결과에서 마스크 안이 실제 결함처럼 보이지 않았다. 대신 **색이 과포화된 무지개빛 artifact**가 채워졌다.

- 정량 지표도 논문보다 크게 나빴다.
  - KID(×10³): bottle 77.9 / hazelnut 81.0 / zipper 291.8 (논문 30.99 / 1.13 / 34.91)
  - 분류 정확도: 60.5 / 52.1 / 18.3% (논문 97.56 / 100 / 90.91%)
- 그림: `figures/noisy_generation/samples.png`
  - 행은 bottle/broken_large #0, hazelnut/crack #3, zipper/broken_teeth #1, zipper/rough #2.
  - 열은 정상 이미지, 마스크, 생성 결과.

![samples](figures/noisy_generation/samples.png)

## 2. 생성 설정 (문제 발생 당시)

| 항목 | 값 | 출처 |
|---|---|---|
| Base model | `sd2-community/stable-diffusion-2-inpainting` | 논문 |
| Scheduler | DDIM, 50 step | 논문 |
| Guidance scale (CFG) | **7.5** | 초안 코드 기본값 (`model.generate`, `inference.py --guidance_scale`). 논문에는 값 없음 |
| 생성 dtype | float16 | 초안 코드 (`inference.py`) |
| LFS | 8개 샘플 중 마스크 내 LPIPS 최대 선택 | 논문 |
| 프롬프트 | `"A <obj> with sks"` | 논문 P_obj |

학습 설정(`outputs/flux_mvtec7/<obj>/<type>/train_config.json`)은 논문과 같았다. fp32, rank 8 / alpha 16 / dropout 0.1, LR UNet 2e-4 / TE 4e-5, warmup 100, batch 4, 2000 step, loss 가중치 0.5 / 0.2 / 0.05.

## 3. 세운 가설

1. checkpoint 로딩 실패. `utils.load_checkpoint`는 키가 맞지 않으면 조용히 건너뛰므로, LoRA가 실제로 반영되지 않았을 수 있다.
2. 학습 발산. LoRA 가중치에 NaN이 생겼거나 값이 폭주했을 수 있다.
3. fp16 정밀도. 커스텀 `AttentionStoreProcessor`는 diffusers 기본 processor와 달리 `upcast_attention`과 `baddbmm` scale 처리를 하지 않는다. 그래서 fp16에서 attention score가 overflow할 수 있다.
4. 생성 pipeline 또는 attention processor 자체의 버그.
5. 학습·생성 간 데이터 불일치. 이미지 범위([-1,1] vs [0,1]), BGR/RGB, 마스크 규약, masked image 구성이 어긋났을 수 있다.
6. Classifier-free guidance scale 과다.

## 4. 시도한 진단과 결과

### 4.1 checkpoint 내용 점검 (가설 1, 2)
- **방법:** `hazelnut/crack/checkpoint_final.pt`를 CPU로 불러 키 수, LoRA A/B 크기, NaN 여부를 확인했다.
- **결과:**
  - `unet_lora` 256개: |A| 평균 0.101, |B| 평균 0.0075, |B| 최대 0.082, NaN 0
  - `text_encoder_lora` 184개: |A| 평균 0.100, |B| 평균 0.0011, |B| 최대 0.015, NaN 0
  - `learned_embedding` norm 0.33, dtype float32
- **판단:** 값이 정상 범위이고 NaN도 없다. 발산이 아니다.

### 4.2 checkpoint 로딩 반영 여부 (가설 1)
- **방법:** `DefectFillModel` 생성 직후와 `load_checkpoint` 이후의 UNet `lora_B` 텐서를 비교했다 (`diag_gen.py`).
- **결과:** `unet lora_B changed by load: 128/128`. fp16과 fp32에서 같았다.
- **판단:** 로딩은 정상이다.

### 4.3 학습 데이터 경로 점검 (가설 5)
- **방법:** `get_data_loaders(..., layout="flux_mvtec7")`로 hazelnut/crack 배치 하나를 뽑아 확인하고, `train.py` 코드를 읽었다.
- **결과:**
  - image `(4,3,512,512)`, 범위 [-0.85, 1.0]: `A.Normalize(0.5, 0.5)`로 [-1,1]이 됨.
  - `cv2.cvtColor(BGR2RGB)`가 적용됨.
  - mask `(4,512,512)`, 값 {0,1}. `train.py`에서 `unsqueeze(1)`을 함.
  - masked image는 `I·(1−M)`(학습)과 `image·(1−mask)`(생성)로 같은 방식이다.
  - VAE latent에 `scaling_factor`를 적용하는 것도 학습과 생성이 같다.
  - mask latent는 둘 다 nearest interpolate로 만든다.
  - 학습 noise는 같은 config의 `DDPMScheduler.add_noise`를 쓰고, 예측 대상은 epsilon이다.
- **판단:** 학습과 생성 사이에 불일치는 없다.

### 4.4 fp16 vs fp32 (가설 3)
- **방법:** 같은 이미지(hazelnut/crack #3), 같은 마스크, seed 0으로 fp16과 fp32 각각 생성했다 (`diag_gen.py`).
- **결과:** 픽셀 값 범위와 결과 이미지가 사실상 같았다. gs 7.5 기준 fp16은 min −0.211 / max 1.254, fp32는 min −0.212 / max 1.243. NaN 없음.
- **판단:** 정밀도 문제가 아니다.
- **그림:** `figures/noisy_generation/diag_fp16.png`, `diag_fp32.png`. 열은 원본, LoRA gs7.5, LoRA gs3, LoRA gs1, LoRA 끔 gs7.5.

![fp16](figures/noisy_generation/diag_fp16.png)

### 4.5 LoRA를 끈 base 모델 (가설 4)
- **방법:** `unet.disable_adapter()`와 `text_encoder.disable_adapter()`를 켠 상태에서 같은 `model.generate()`(커스텀 attention processor 포함)로 gs 7.5 생성했다.
- **결과:** 프롬프트의 "sks"를 모르는 base 모델이라 마스크 안이 녹색 이끼 같은 질감으로 채워졌다. 하지만 색 과포화나 무지개 artifact는 없었다. 범위는 min −0.136 / max 0.763.
- **판단:** 생성 루프, background 보존, 커스텀 attention processor는 정상이다. 문제는 학습된 LoRA와 CFG의 조합에서만 생긴다.

### 4.6 guidance scale 변화 (가설 6)
- **방법:** 같은 조건에서 gs만 7.5 / 3 / 1로 바꿨다 (4.4 그림의 2~4열).
- **결과:**
  - gs 7.5: 흰색과 파란색 과포화 artifact
  - gs 3: 일부 과포화
  - gs 1: 자연스러운 크랙 (갈색 껍질이 깨지고 안쪽이 드러남). 값 범위도 [0.043, 0.891]로 정상 범위에 들어옴.
- **판단:** gs가 주원인이다.

### 4.7 학습 진행(step)과 gs의 상호작용
- **방법:** step 500 / 1000 / final(2000) checkpoint 각각을 gs 1 / 2 / 4 / 7.5로 생성했다 (`diag_ckpt.py`). hazelnut/crack #3과 zipper/broken_teeth #1 두 경우를 봤다.
- **결과:**
  - **hazelnut:**
    - step 500에서는 gs 1~2에서 결함이 약하게만 생긴다. gs 7.5에서는 분홍 줄무늬가 생긴다.
    - step 1000과 final에서는 gs 1~2에서 사실적인 크랙이 생긴다.
    - gs 4부터 보라색·흰색 과포화가 나타나고, gs 7.5에서 심해진다.
  - **zipper:**
    - gs 1~2에서는 이빨 형태의 결함이 자연스럽다.
    - gs 4부터 청록색 점이 생기고, gs 7.5에서 무지개 패턴이 생긴다. gs 7.5에서는 마스크 밖 배경 톤도 밝아진다 (VAE 디코딩 시 과포화된 latent의 영향).
  - 같은 gs에서도 학습 step이 늘수록 과포화가 강해진다.
- **해석:**
  - CFG는 `ε_uncond + s·(ε_cond − ε_uncond)`이다.
  - 학습이 진행되면 조건부 예측("…with sks")이 무조건부 예측("")에서 크게 멀어진다. 학습에서 빈 프롬프트를 한 번도 쓰지 않았기 때문이다.
  - 그 차이에 s=7.5를 곱하면 latent가 분포 밖으로 나가 색이 과포화된다.
- **그림:** `figures/noisy_generation/ckpt_hazelnut.png`, `ckpt_zipper.png`. 행은 step 500 / 1000 / final, 열은 원본, gs 1 / 2 / 4 / 7.5.

![ckpt_hazelnut](figures/noisy_generation/ckpt_hazelnut.png)
![ckpt_zipper](figures/noisy_generation/ckpt_zipper.png)

### 4.8 논문과 코드에서 guidance 설정 확인
- **논문:** 본문과 Appendix에 guidance scale 값이 없다.
  - "guidance"는 Related Work의 CLiC "cross-attention guidance [5]" 한 번뿐이다. CFG와 무관하다.
  - 생성 설정은 "DDIM scheduler with 50 denoising steps"만 명시되어 있다.
- **코드:**
  - 학습(`train.py`)에는 CFG와 빈 프롬프트 dropout이 없다.
  - gs 7.5는 `model.generate()`와 `inference.py --guidance_scale`의 기본값이다. diffusers 기본값과 같으며, 초안에서 들어온 값이다.

### 4.9 loss 로그 점검 (부수 발견)
- **방법:** `hazelnut/crack` tensorboard 로그를 8구간으로 나눠 평균을 냈다.

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| L_def | 1.067 | 0.730 | 0.519 | 0.393 | 0.342 | 0.291 | 0.296 | 0.225 |
| L_obj | 0.644 | 0.499 | 0.470 | 0.436 | 0.433 | 0.419 | 0.418 | 0.362 |
| L_attn | 0.0341 | 0.0335 | 0.0330 | 0.0322 | 0.0322 | 0.0319 | 0.0318 | 0.0315 |

- **발견:** 초기 L_def가 1.07로, noise 분산(1)보다도 크다. 이상해서 코드를 확인했다.
  - `model.compute_masked_mse`는 `sum(mask·(ε̂−ε)²) / sum(mask)`이다.
  - 분자는 latent 4채널을 모두 더하고, 분모는 1채널 마스크 합이다.
  - 그래서 L_def와 L_obj가 원소별 MSE의 **4배**로 계산된다. 원소별 값은 0.27 → 0.056이다.
- **영향:**
  - Adam은 gradient 크기를 정규화하므로 학습 속도 자체에 대한 영향은 작다.
  - 하지만 L_def와 L_obj만 4배가 되므로, L_attn(가중치 0.05)의 상대 기여가 사실상 1/4로 줄어든다.
  - L_attn은 2000 step 동안 0.034 → 0.032로 거의 줄지 않았다.
- **상태:** 미수정. 재학습이 필요하므로 guidance 비교 결과를 보고 결정한다.

## 5. 결론

| 가설 | 결과 | 근거 |
|---|---|---|
| checkpoint 로딩 실패 | 아님 | 4.2: lora_B 128/128 반영 |
| 학습 발산 | 아님 | 4.1: NaN 없음, 값 정상 범위 |
| fp16 정밀도 | 아님 | 4.4: fp16과 fp32 결과 동일 |
| pipeline·attention processor 버그 | 아님 | 4.5: LoRA를 끈 base 모델은 정상 |
| 학습·생성 데이터 불일치 | 아님 | 4.3 |
| **guidance scale 과다 (7.5)** | **주원인** | 4.6, 4.7: gs 1~2에서 사실적, gs 4 이상에서 과포화. 학습이 진행될수록 심해짐 |
| masked MSE 채널 정규화 (×4) | 부수 문제 | 4.9: L_attn 상대 가중치가 약화됨. noisy의 직접 원인은 아님 |

## 6. 후속 조치

1. **guidance scale 비교 (진행 중, 2026-12-07 시작).**
   - gs 1 / 1.5 / 2로 결함 종류별 10장을 생성하고, 기존 gs 7.5 결과의 같은 번호 10장(0000~0009, 같은 seed·마스크)과 비교한다. 대상은 bottle, hazelnut, zipper 14개 결함 종류.
   - 측정: KID(test 전체 / 학습 1/3 제외), IC-LPIPS (`scripts/compare_guidance.sh`, 결과 `outputs/guidance_compare/gs*/quality/`).
   - 처음에는 종류별 100장으로 시작했지만, 사용자 요청으로 10장으로 줄였다.
   - 10장은 KID·IC-LPIPS 추정 분산이 커서, 수치는 경향 확인용이고 판단은 시각 비교를 같이 본다.
2. gs 확정 후 정량평가 대상 객체를 재생성하고 다운스트림을 재평가한다.
3. 필요하면 `compute_masked_mse`를 채널 평균으로 고쳐 재학습한다. 학습 시 빈 프롬프트 dropout(CFG 대응) 도입도 검토한다. 둘 다 논문에 명시되지 않은 사항이므로 보고서에 구분해 기재한다.
