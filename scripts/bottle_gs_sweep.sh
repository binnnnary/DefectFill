#!/usr/bin/env bash
# bottle guidance scale 비교: gs별로 결함 종류당 100장 생성 → KID(all/heldout), IC-LPIPS 측정
# 7.5(기본값)는 기존 1000장의 앞 100장과 같은 이미지 (계획·seed가 output_idx로 결정)
# 실제 이미지: outputs/mvtec_real/bottle/test/<type> (FLUX_mvtec7 train 1/3 + test 2/3 = MVTec test 전체, symlink)
# 사용법: bash scripts/bottle_gs_sweep.sh
set -u
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$PROJECT_DIR/outputs/generated/bottle_gs"
EVAL_ROOT="$PROJECT_DIR/outputs/quality_eval/bottle_gs"
GS_LIST=(${GS_LIST:-1.0 3.0 7.5})
mkdir -p "$ROOT" "$EVAL_ROOT"
LOG="$ROOT/sweep.log"

# 1) 이전 생성(wood)이 끝날 때까지 대기
while ps -u "$USER" -o cmd | grep "inferenc[e].py" | grep -q "object_class wood"; do sleep 60; done
echo "[$(date '+%F %T')] previous generation finished" >> "$LOG"

# 2) gs별 100장 생성 (GPU 0·1에 2개, 2·3에 3개씩)
for gs in "${GS_LIST[@]}"; do
    echo "[$(date '+%F %T')] generate gs=$gs" >> "$LOG"
    GS="$gs" GPUS="0 0 1 1 2 2 2 3 3 3" bash "$PROJECT_DIR/scripts/generate_sharded.sh" "$ROOT/gs$gs" 100 bottle
done

# 3) gs별 품질 평가 (GPU 0~2에 하나씩 병렬)
i=0
for gs in "${GS_LIST[@]}"; do
    MVTEC="$PROJECT_DIR/outputs/mvtec_real" GEN_ROOT="$ROOT/gs$gs" \
    DATA_ROOT="$PROJECT_DIR/outputs/anodiff_format/bottle_gs/gs$gs" OUT="$EVAL_ROOT/gs$gs" \
        bash "$PROJECT_DIR/scripts/eval_quality.sh" "$i" bottle &
    i=$(( i + 1 ))
done
wait
echo "[$(date '+%F %T')] all done" >> "$LOG"
