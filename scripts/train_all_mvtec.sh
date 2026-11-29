#!/usr/bin/env bash
# FLUX_mvtec7(이미 1/3 split된 train set)의 모든 MVTec 결함 카테고리를 하나씩 학습 (논문: 카테고리별 개념 학습)
# 사용법: bash scripts/train_all_mvtec.sh [GPU_ID] [DATA_DIR] [OUT_ROOT]
# 이미 checkpoint_final.pt가 있는 카테고리는 건너뜀 (중단 후 재실행 가능)
set -u

GPU_ID="${1:-1}"
DATA_DIR="${2:-$HOME/Data/FLUX_mvtec7}"
OUT_ROOT="${3:-$(cd "$(dirname "$0")/.." && pwd)/outputs/flux_mvtec7}"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"

mkdir -p "$OUT_ROOT"
SUMMARY="$OUT_ROOT/summary.log"
echo "[$(date '+%F %T')] start: GPU=$GPU_ID DATA=$DATA_DIR OUT=$OUT_ROOT" >> "$SUMMARY"

for obj_dir in "$DATA_DIR"/*/; do
    obj="$(basename "$obj_dir")"
    for type_dir in "$obj_dir"train/*/; do
        dtype="$(basename "$type_dir")"
        [ "$dtype" = "good" ] && continue
        out="$OUT_ROOT/$obj/$dtype"
        if [ -f "$out/checkpoints/checkpoint_final.pt" ]; then
            echo "[$(date '+%F %T')] skip $obj/$dtype (done)" >> "$SUMMARY"
            continue
        fi
        mkdir -p "$out"
        echo "[$(date '+%F %T')] train $obj/$dtype" >> "$SUMMARY"
        start=$(date +%s)
        CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$PROJECT_DIR/train.py" \
            --data_dir "$DATA_DIR" \
            --data_layout flux_mvtec7 \
            --object_class "$obj" \
            --defect_type "$dtype" \
            --output_dir "$out" \
            --max_train_steps 2000 \
            --save_steps 500 \
            --seed 0 \
            > "$out/stdout.log" 2>&1
        code=$?
        echo "[$(date '+%F %T')] end $obj/$dtype exit=$code ($(( $(date +%s) - start ))s)" >> "$SUMMARY"
    done
done
echo "[$(date '+%F %T')] all done" >> "$SUMMARY"
