#!/usr/bin/env bash
# AnomalyDiffusion 평가 코드(~/Drive/anomalydiffusion)로 DefectFill 생성 결과의 다운스트림 평가 (논문 Sec. 4.2)
#   localization : train-localization.py (UNet + focal loss) -> test-localization.py (AUROC/AP/F1-max/PRO)
#   classification: train-classification.py (ResNet-34)      -> test-classification.py (accuracy)
# 테스트는 MVTec test의 결함 이미지 중 앞 1/3을 제외한 나머지 2/3 (+ good 전체) — AnomalyDiffusion 로더 기본 동작
# 객체는 순차 실행. 사용법: bash scripts/eval_anodiff.sh <GPU_ID> <obj1> [obj2 ...]
# 기본은 evaluation/anodiff/ (복사본, 종류별 MAX_PER_CLASS=1000장 사용).
#   원본 코드(500장 제한)로 돌리려면: ANODIFF_DIR=~/Drive/anomalydiffusion LOC_EXTRA_ARGS= CLF_EXTRA_ARGS= EVAL_ROOT=... bash ...
#   실제 학습 결함 이미지까지 합쳐 학습: ANODIFF_DIR=$PWD/evaluation/anodiff_real LOC_EXTRA_ARGS="--max_per_class 1000 --gen_index random --loc_length 1000 --add_real_train" CLF_EXTRA_ARGS="--max_per_class 1000 --add_real_train" EVAL_ROOT=outputs/anodiff_eval/flux_mvtec7_n1000_real
set -u

GPU_ID="$1"; shift
OBJECTS=("$@")
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# [초안] ANODIFF_DIR="${ANODIFF_DIR:-$HOME/Drive/anomalydiffusion}"
ANODIFF_DIR="${ANODIFF_DIR:-$PROJECT_DIR/evaluation/anodiff}"
MAX_PER_CLASS="${MAX_PER_CLASS:-1000}"
# 복사본 전용 옵션 (원본 코드에는 없음)
LOC_EXTRA_ARGS="${LOC_EXTRA_ARGS---max_per_class $MAX_PER_CLASS --gen_index random --loc_length $MAX_PER_CLASS}"
CLF_EXTRA_ARGS="${CLF_EXTRA_ARGS---max_per_class $MAX_PER_CLASS}"
PYTHON="${EVAL_PYTHON:-$HOME/.venv_anomaly_editor/bin/python}"   # AnomalyDiffusion 평가에 써오던 환경
MVTEC="${MVTEC:-$HOME/Data/mvtec}"
GEN_ROOT="${GEN_ROOT:-$PROJECT_DIR/outputs/generated/flux_mvtec7}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR/outputs/anodiff_format/flux_mvtec7}"
# [초안] EVAL_ROOT="${EVAL_ROOT:-$PROJECT_DIR/outputs/anodiff_eval/flux_mvtec7}"  (원본 코드, 500장 결과)
EVAL_ROOT="${EVAL_ROOT:-$PROJECT_DIR/outputs/anodiff_eval/flux_mvtec7_n${MAX_PER_CLASS}}"
DATA_NAME=defectfill
LOC_SAVE="$EVAL_ROOT/checkpoints/localization"
LOC_CKPT="$LOC_SAVE/${DATA_NAME}_none/bs_8"            # train-localization.py 저장 규칙
CLF_SAVE="$EVAL_ROOT/checkpoints/classification"
CLF_CKPT="$CLF_SAVE/none"                               # train-classification.py 저장 규칙
LOG="$EVAL_ROOT/logs"
mkdir -p "$LOG"
SUMMARY="$EVAL_ROOT/summary.log"

# 1) 생성 결과 -> AnomalyDiffusion 폴더 구조 (symlink)
# [추가] SKIP_PREPARE=1이면 symlink 준비를 건너뜀 (여러 평가가 동시에 돌 때 이미 준비된 링크를 다시 만들며 충돌하는 것 방지)
if [ "${SKIP_PREPARE:-0}" != 1 ]; then
    "$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/prepare_anodiff_eval.py" \
        --gen_root "$GEN_ROOT" --out_root "$DATA_ROOT" --mvtec_path "$MVTEC" --objects "${OBJECTS[@]}" \
        >> "$LOG/prepare.log" 2>&1 || { echo "prepare failed" >> "$SUMMARY"; exit 1; }
fi

run() {  # run <name> <cmd...>
    local name="$1"; shift
    echo "[$(date '+%F %T')] start $name" >> "$SUMMARY"
    local start; start=$(date +%s)
    # [초안] ( cd "$ANODIFF_DIR" && CUDA_VISIBLE_DEVICES="$GPU_ID" "$@" ) > "$LOG/$name.log" 2>&1
    # cwd를 EVAL_ROOT로 두어 test-localization.py의 results/ 출력이 평가 폴더에 생기도록 함 (스크립트는 절대 경로 실행)
    ( cd "$EVAL_ROOT" && CUDA_VISIBLE_DEVICES="$GPU_ID" "$@" ) > "$LOG/$name.log" 2>&1
    echo "[$(date '+%F %T')] end $name exit=$? ($(( $(date +%s) - start ))s)" >> "$SUMMARY"
}

echo "[$(date '+%F %T')] start: GPU=$GPU_ID OBJECTS=${OBJECTS[*]}" >> "$SUMMARY"
for obj in "${OBJECTS[@]}"; do
    run "loc_train_$obj" "$PYTHON" "$ANODIFF_DIR/train-localization.py" $LOC_EXTRA_ARGS \
        --generated_data_path "$DATA_ROOT" --mvtec_path "$MVTEC" \
        --save_path "$LOC_SAVE" --log_path "$LOG/tb" --data_name "$DATA_NAME" \
        --sample_name "$obj" --gpu_id 0 --bs 8 --epochs 200
    run "loc_test_$obj" "$PYTHON" "$ANODIFF_DIR/test-localization.py" \
        --mvtec_path "$MVTEC" --checkpoint_path "$LOC_CKPT" --sample_name "$obj" --gpu_id 0
    run "clf_train_$obj" "$PYTHON" "$ANODIFF_DIR/train-classification.py" $CLF_EXTRA_ARGS \
        --generated_data_path "$DATA_ROOT" --mvtec_path "$MVTEC" \
        --checkpoint_path "$CLF_SAVE" --sample_name "$obj" --bs 8 --epochs 30
    run "clf_test_$obj" "$PYTHON" "$ANODIFF_DIR/test-classification.py" $CLF_EXTRA_ARGS \
        --generated_data_path "$DATA_ROOT" --mvtec_path "$MVTEC" \
        --checkpoint_path "$CLF_CKPT" --sample_name "$obj"
done
# test-localization.py는 결과 csv를 <ANODIFF_DIR>/results/<ckpt 경로의 '/'를 '_'로>/result.csv 에 기록 -> 복사
# [초안] cp "$ANODIFF_DIR/results/${LOC_CKPT//\//_}/result.csv" "$EVAL_ROOT/localization_result.csv" 2>/dev/null
cp "$EVAL_ROOT/results/${LOC_CKPT//\//_}/result.csv" "$EVAL_ROOT/localization_result.csv" 2>/dev/null
grep -H "Accuracy\|Wrong indices" "$LOG"/clf_test_*.log > "$EVAL_ROOT/classification_result.txt" 2>/dev/null
echo "[$(date '+%F %T')] all done" >> "$SUMMARY"
