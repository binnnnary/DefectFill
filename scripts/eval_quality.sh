#!/usr/bin/env bash
# 생성 이미지 품질/다양성 측정 (논문 Sec. 4.1): evaluation/cal_kid_edit.py (KID), evaluation/cal_ic_lpips.py (IC-LPIPS)
# 입력은 prepare_anodiff_eval.py가 만든 <DATA_ROOT>/<obj>/<type>/image/ (symlink)
# KID는 실제 이미지 범위 2가지로 측정: all(원본 코드 동작, test 전체) / heldout(학습에 쓴 앞 1/3 제외, 논문 기준)
# 사용법: bash scripts/eval_quality.sh <GPU_ID> <obj1> [obj2 ...]
#   PREP_LIMIT=N: 결함 종류별 앞 N장만 측정 (prepare_anodiff_eval.py --limit)
set -u

GPU_ID="$1"; shift
OBJECTS=("$@")
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${EVAL_PYTHON:-$HOME/.venv_anomaly_editor/bin/python}"
MVTEC="${MVTEC:-$HOME/Data/mvtec}"
GEN_ROOT="${GEN_ROOT:-$PROJECT_DIR/outputs/generated/flux_mvtec7}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR/outputs/anodiff_format/flux_mvtec7}"
OUT="${OUT:-$PROJECT_DIR/outputs/quality_eval/flux_mvtec7}"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.log"

# [추가] SKIP_PREPARE=1이면 symlink 준비를 건너뜀 (여러 평가가 동시에 돌 때 이미 준비된 링크를 다시 만들며 충돌하는 것 방지)
if [ "${SKIP_PREPARE:-0}" != 1 ]; then
    "$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/prepare_anodiff_eval.py" \
        --gen_root "$GEN_ROOT" --out_root "$DATA_ROOT" --mvtec_path "$MVTEC" --objects "${OBJECTS[@]}" \
        ${PREP_LIMIT:+--limit $PREP_LIMIT --expect $PREP_LIMIT} \
        >> "$OUT/prepare.log" 2>&1 || { echo "prepare failed" >> "$SUMMARY"; exit 1; }
fi

run() {
    local name="$1"; shift
    echo "[$(date '+%F %T')] start $name" >> "$SUMMARY"
    local start; start=$(date +%s)
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$@" > "$OUT/$name.log" 2>&1
    echo "[$(date '+%F %T')] end $name exit=$? ($(( $(date +%s) - start ))s)" >> "$SUMMARY"
}

echo "[$(date '+%F %T')] start: GPU=$GPU_ID OBJECTS=${OBJECTS[*]}" >> "$SUMMARY"
for split in all heldout; do
    run "kid_$split" "$PYTHON" "$PROJECT_DIR/evaluation/cal_kid_edit.py" \
        --real_path "$MVTEC" --generated_path "$DATA_ROOT" --output_path "$OUT" \
        --category "${OBJECTS[@]}" --real_split "$split" --seed 0
done
run "ic_lpips" "$PYTHON" "$PROJECT_DIR/evaluation/cal_ic_lpips.py" \
    --mvtec_path "$MVTEC" --gen_path "$DATA_ROOT" --output_path "$OUT" --category "${OBJECTS[@]}"
echo "[$(date '+%F %T')] all done" >> "$SUMMARY"
