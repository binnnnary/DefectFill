#!/usr/bin/env bash
# AnomalyDiffusion 평가 코드(~/Drive/anomalydiffusion)로 DefectFill 생성 결과의 다운스트림 평가 (논문 Sec. 4.2)
#   localization : train-localization.py (UNet + focal loss) -> test-localization.py (AUROC/AP/F1-max/PRO)
#   classification: train-classification.py (ResNet-34)      -> test-classification.py (accuracy)
# 테스트는 MVTec test의 결함 이미지 중 앞 1/3을 제외한 나머지 2/3 (+ good 전체) — AnomalyDiffusion 로더 기본 동작
# 객체는 순차 실행. 사용법: bash scripts/eval_anodiff.sh <GPU_ID> <obj1> [obj2 ...]
set -u

GPU_ID="$1"; shift
OBJECTS=("$@")
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ANODIFF_DIR="${ANODIFF_DIR:-$HOME/Drive/anomalydiffusion}"
PYTHON="${EVAL_PYTHON:-$HOME/.venv_anomaly_editor/bin/python}"   # AnomalyDiffusion 평가에 써오던 환경
MVTEC="${MVTEC:-$HOME/Data/mvtec}"
GEN_ROOT="${GEN_ROOT:-$PROJECT_DIR/outputs/generated/flux_mvtec7}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR/outputs/anodiff_format/flux_mvtec7}"
EVAL_ROOT="${EVAL_ROOT:-$PROJECT_DIR/outputs/anodiff_eval/flux_mvtec7}"
DATA_NAME=defectfill
LOC_SAVE="$EVAL_ROOT/checkpoints/localization"
LOC_CKPT="$LOC_SAVE/${DATA_NAME}_none/bs_8"            # train-localization.py 저장 규칙
CLF_SAVE="$EVAL_ROOT/checkpoints/classification"
CLF_CKPT="$CLF_SAVE/none"                               # train-classification.py 저장 규칙
LOG="$EVAL_ROOT/logs"
mkdir -p "$LOG"
SUMMARY="$EVAL_ROOT/summary.log"

# 1) 생성 결과 -> AnomalyDiffusion 폴더 구조 (symlink)
"$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/prepare_anodiff_eval.py" \
    --gen_root "$GEN_ROOT" --out_root "$DATA_ROOT" --mvtec_path "$MVTEC" --objects "${OBJECTS[@]}" \
    >> "$LOG/prepare.log" 2>&1 || { echo "prepare failed" >> "$SUMMARY"; exit 1; }

run() {  # run <name> <cmd...>
    local name="$1"; shift
    echo "[$(date '+%F %T')] start $name" >> "$SUMMARY"
    local start; start=$(date +%s)
    ( cd "$ANODIFF_DIR" && CUDA_VISIBLE_DEVICES="$GPU_ID" "$@" ) > "$LOG/$name.log" 2>&1
    echo "[$(date '+%F %T')] end $name exit=$? ($(( $(date +%s) - start ))s)" >> "$SUMMARY"
}

echo "[$(date '+%F %T')] start: GPU=$GPU_ID OBJECTS=${OBJECTS[*]}" >> "$SUMMARY"
for obj in "${OBJECTS[@]}"; do
    run "loc_train_$obj" "$PYTHON" train-localization.py \
        --generated_data_path "$DATA_ROOT" --mvtec_path "$MVTEC" \
        --save_path "$LOC_SAVE" --log_path "$LOG/tb" --data_name "$DATA_NAME" \
        --sample_name "$obj" --gpu_id 0 --bs 8 --epochs 200
    run "loc_test_$obj" "$PYTHON" test-localization.py \
        --mvtec_path "$MVTEC" --checkpoint_path "$LOC_CKPT" --sample_name "$obj" --gpu_id 0
    run "clf_train_$obj" "$PYTHON" train-classification.py \
        --generated_data_path "$DATA_ROOT" --mvtec_path "$MVTEC" \
        --checkpoint_path "$CLF_SAVE" --sample_name "$obj" --bs 8 --epochs 30
    run "clf_test_$obj" "$PYTHON" test-classification.py \
        --generated_data_path "$DATA_ROOT" --mvtec_path "$MVTEC" \
        --checkpoint_path "$CLF_CKPT" --sample_name "$obj"
done
# test-localization.py는 결과 csv를 <ANODIFF_DIR>/results/<ckpt 경로의 '/'를 '_'로>/result.csv 에 기록 -> 복사
cp "$ANODIFF_DIR/results/${LOC_CKPT//\//_}/result.csv" "$EVAL_ROOT/localization_result.csv" 2>/dev/null
grep -H "Accuracy\|Wrong indices" "$LOG"/clf_test_*.log > "$EVAL_ROOT/classification_result.txt" 2>/dev/null
echo "[$(date '+%F %T')] all done" >> "$SUMMARY"
