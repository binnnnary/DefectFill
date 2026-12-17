#!/usr/bin/env bash
# gs 3.0 생성 결과 평가 (생성 완료된 객체만) + 품질 평가 코드 2종 비교
#   1) 다운스트림 (실제 학습 결함 이미지 포함, --add_real_train): localization + classification
#   2) 품질 A: evaluation/cal_kid_edit.py, cal_ic_lpips.py (사용자 코드, scripts/eval_quality.sh)
#   3) 1), 2) 완료 후 품질 B: evaluate.py (기존 저장소 코드), 결함 종류별 실행
# 출력: outputs/eval/flux_mvtec7_gs3.0/
#   downstream_real/<obj>/      : eval_anodiff.sh 결과 (localization_result.csv, classification_result.txt)
#   quality_cal/                : 사용자 코드 결과 (KID all/heldout, IC-LPIPS)
#   quality_evaluate_py/        : evaluate.py 결과 (<obj>.csv, logs/<obj>_<type>.log)
# 사용법: GPU_A=2 GPU_B=3 bash scripts/eval_gs3_compare.sh "bottle hazelnut zipper" "capsule carpet leather"
set -u
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
GROUP_A=($1); GROUP_B=($2)
ALL=("${GROUP_A[@]}" "${GROUP_B[@]}")
GPU_A="${GPU_A:-2}"; GPU_B="${GPU_B:-3}"
export MVTEC="$PROJECT_DIR/outputs/mvtec_real"
export GEN_ROOT="$PROJECT_DIR/outputs/generated/flux_mvtec7_gs3.0"
export DATA_ROOT="$PROJECT_DIR/outputs/anodiff_format/flux_mvtec7_gs3.0"
ROOT="$PROJECT_DIR/outputs/eval/flux_mvtec7_gs3.0"
mkdir -p "$ROOT"
LOG="$ROOT/pipeline.log"
echo "[$(date '+%F %T')] start: A(GPU$GPU_A)=${GROUP_A[*]} B(GPU$GPU_B)=${GROUP_B[*]}" >> "$LOG"

# 평가용 symlink를 미리 한 번 생성 (여러 평가가 동시에 만들 때의 충돌 방지)
.venv/bin/python scripts/prepare_anodiff_eval.py --gen_root "$GEN_ROOT" --out_root "$DATA_ROOT" \
    --mvtec_path "$MVTEC" --objects "${ALL[@]}" >> "$LOG" 2>&1 || { echo "prepare failed" >> "$LOG"; exit 1; }

downstream() {  # downstream <gpu> <obj...>
    local g="$1"; shift
    for obj in "$@"; do
        ANODIFF_DIR="$PROJECT_DIR/evaluation/anodiff_real" \
        LOC_EXTRA_ARGS="--max_per_class 1000 --gen_index random --loc_length 1000 --add_real_train" \
        CLF_EXTRA_ARGS="--max_per_class 1000 --add_real_train" \
        EVAL_ROOT="$ROOT/downstream_real/$obj" \
            bash scripts/eval_anodiff.sh "$g" "$obj"
        echo "[$(date '+%F %T')] downstream done $obj (GPU$g)" >> "$LOG"
    done
}

# [변경 전] 1), 2) 병렬 실행 (GPU_A에 프로세스 2개가 올라감)
# downstream "$GPU_A" "${GROUP_A[@]}" &
# downstream "$GPU_B" "${GROUP_B[@]}" &
# OUT="$ROOT/quality_cal" bash scripts/eval_quality.sh "$GPU_A" "${ALL[@]}" &
# wait
# GPU당 프로세스 1개: GPU_A는 다운스트림 A가 끝난 뒤 품질 A를 이어서 실행
( downstream "$GPU_A" "${GROUP_A[@]}"
  OUT="$ROOT/quality_cal" bash scripts/eval_quality.sh "$GPU_A" "${ALL[@]}"
  echo "[$(date '+%F %T')] quality_cal done (GPU$GPU_A)" >> "$LOG" ) &
downstream "$GPU_B" "${GROUP_B[@]}" &
wait
echo "[$(date '+%F %T')] downstream + quality_cal done" >> "$LOG"

# 3) evaluate.py (결함 종류별). real_dir = MVTec test 결함 이미지 전체 (cal_kid_edit.py의 all과 같은 범위)
EV="$ROOT/quality_evaluate_py"
mkdir -p "$EV/logs"
evaluate_py() {  # evaluate_py <gpu> <obj...>
    local g="$1"; shift
    for obj in "$@"; do
        local ctype=object
        case "$obj" in carpet|grid|leather|tile|wood) ctype=texture ;; esac
        for d in "$GEN_ROOT/$obj"/*/; do
            local t; t="$(basename "$d")"
            CUDA_VISIBLE_DEVICES="$g" .venv/bin/python evaluate.py \
                --generated_dir "$GEN_ROOT/$obj/$t" --real_dir "$MVTEC/$obj/test/$t" \
                --output_csv "$EV/$obj.csv" --class_name "$obj/$t" --config_name gs3.0 \
                --category_type "$ctype" --ic_lpips_mode clustered \
                > "$EV/logs/${obj}_$t.log" 2>&1
            echo "[$(date '+%F %T')] evaluate.py $obj/$t exit=$? (GPU$g)" >> "$LOG"
        done
    done
}
evaluate_py "$GPU_A" "${GROUP_A[@]}" &
evaluate_py "$GPU_B" "${GROUP_B[@]}" &
wait
echo "[$(date '+%F %T')] all done" >> "$LOG"
