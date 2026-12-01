#!/usr/bin/env bash
# 객체별로 총 N장의 결함 이미지를 생성 (결함 종류 수로 균등 분배, 나머지는 앞 종류부터 1장씩)
# 각 객체는 별도 프로세스로 병렬 실행, 결함 종류는 객체 내에서 순차 실행
# 학습이 아직 안 끝난 카테고리는 checkpoint_final.pt가 생길 때까지 대기
# 사용법: bash scripts/generate_objects.sh <GPU_ID> <TOTAL_PER_OBJECT> <obj1> [obj2 ...]
set -u

GPU_ID="$1"; TOTAL="$2"; shift 2
OBJECTS=("$@")
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"
DATA_DIR="${DATA_DIR:-$HOME/Data/FLUX_mvtec7}"
CKPT_ROOT="${CKPT_ROOT:-$PROJECT_DIR/outputs/flux_mvtec7}"
OUT_ROOT="${OUT_ROOT:-$PROJECT_DIR/outputs/generated/flux_mvtec7}"
mkdir -p "$OUT_ROOT"
SUMMARY="$OUT_ROOT/summary.log"

gen_object() {
    local obj="$1"
    local types=()
    for d in "$DATA_DIR/$obj"/train/*/; do
        local t; t="$(basename "$d")"
        [ "$t" = "good" ] || types+=("$t")
    done
    local n=${#types[@]}
    local base=$(( TOTAL / n )) rem=$(( TOTAL % n ))
    local i=0
    for t in "${types[@]}"; do
        local cnt=$base
        [ $i -lt $rem ] && cnt=$(( base + 1 ))
        i=$(( i + 1 ))
        local ckpt="$CKPT_ROOT/$obj/$t/checkpoints/checkpoint_final.pt"
        while [ ! -f "$ckpt" ]; do sleep 60; done
        local out="$OUT_ROOT/$obj"
        mkdir -p "$out"
        echo "[$(date '+%F %T')] start $obj/$t ($cnt images)" >> "$SUMMARY"
        local start; start=$(date +%s)
        CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$PROJECT_DIR/inference.py" \
            --checkpoint "$ckpt" \
            --object_class "$obj" \
            --defect_type "$t" \
            --data_dir "$DATA_DIR" \
            --data_layout flux_mvtec7 \
            --mask_split heldout \
            --output_dir "$out" \
            --total_images "$cnt" \
            --num_samples 8 \
            --steps 50 \
            --seed 0 \
            --skip_existing \
            > "$out/stdout_$t.log" 2>&1
        echo "[$(date '+%F %T')] end $obj/$t exit=$? ($(( $(date +%s) - start ))s)" >> "$SUMMARY"
    done
}

echo "[$(date '+%F %T')] start: GPU=$GPU_ID TOTAL=$TOTAL OBJECTS=${OBJECTS[*]}" >> "$SUMMARY"
for obj in "${OBJECTS[@]}"; do
    gen_object "$obj" &
done
wait
echo "[$(date '+%F %T')] all done" >> "$SUMMARY"
