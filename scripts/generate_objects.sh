#!/usr/bin/env bash
# 객체별로 총 N장의 결함 이미지를 생성 (결함 종류 수로 균등 분배, 나머지는 앞 종류부터 1장씩)
# 기본은 객체·결함 종류 모두 순차 실행 (PARALLEL=1이면 객체별 병렬)
# 학습이 아직 안 끝난 카테고리는 checkpoint_final.pt가 생길 때까지 대기
# 사용법: bash scripts/generate_objects.sh <GPU_ID> <TOTAL> <obj1> [obj2 ...]
#   SPLIT_MODE=per_object (기본): TOTAL을 객체 전체 장수로 보고 결함 종류 수로 분배
#   SPLIT_MODE=per_type         : TOTAL을 결함 종류별 장수로 사용 (종류마다 TOTAL장)
#   PARALLEL=0 (기본): 객체를 순차 실행 (obj1의 모든 종류 → obj2 → ...)
#   PARALLEL=1        : 객체별로 별도 프로세스 병렬 실행 (초안 동작)
#   WORKERS=N (N>1)   : 모든 (객체, 결함 종류)를 작업 큐로 만들고 같은 GPU에서 최대 N개를 동시에 실행
#                       (종류 단위로 나눠 객체 간 종류 수 차이로 인한 불균형이 없음. PARALLEL보다 우선)
#   CLAIM=1 (WORKERS 모드): 여러 GPU에서 같은 객체 목록으로 이 스크립트를 실행해도 작업 큐를 공유
#                       ($OUT_ROOT/.claims/<obj>__<type> 디렉토리를 mkdir로 선점한 GPU만 해당 종류를 생성)
#                       새로 시작할 때는 .claims를 먼저 지워야 함
#   GUIDANCE=<float> (기본 7.5 = inference.py 기본값): classifier-free guidance scale. 논문에 값 없음
#   --skip_existing + 결정적 생성 계획/seed 덕분에 TOTAL을 늘려 재실행하면 기존 출력은 유지하고 이어서 생성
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
SPLIT_MODE="${SPLIT_MODE:-per_object}"
PARALLEL="${PARALLEL:-0}"
WORKERS="${WORKERS:-1}"
CLAIM="${CLAIM:-0}"
CLAIM_DIR="$OUT_ROOT/.claims"

# 결함 종류 하나를 생성 (WORKERS 모드에서 사용)
gen_type() {
    local obj="$1" t="$2" cnt="$3"
    local ckpt="$CKPT_ROOT/$obj/$t/checkpoints/checkpoint_final.pt"
    while [ ! -f "$ckpt" ]; do sleep 60; done
    local out="$OUT_ROOT/$obj"
    mkdir -p "$out"
    echo "[$(date '+%F %T')] start $obj/$t GPU=$GPU_ID ($cnt images)" >> "$SUMMARY"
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
        --guidance_scale "$GUIDANCE" \
        --skip_existing \
        >> "$out/stdout_$t.log" 2>&1
    local rc=$?
    echo "[$(date '+%F %T')] end $obj/$t GPU=$GPU_ID exit=$rc ($(( $(date +%s) - start ))s)" >> "$SUMMARY"
}

# 객체별 결함 종류와 장수를 "obj t cnt" 형태로 출력
list_types() {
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
        [ "$SPLIT_MODE" = "per_type" ] && cnt=$TOTAL
        i=$(( i + 1 ))
        echo "$obj $t $cnt"
    done
}
GUIDANCE="${GUIDANCE:-7.5}"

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
        [ "$SPLIT_MODE" = "per_type" ] && cnt=$TOTAL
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
            --guidance_scale "$GUIDANCE" \
            --seed 0 \
            --skip_existing \
            > "$out/stdout_$t.log" 2>&1
        echo "[$(date '+%F %T')] end $obj/$t exit=$? ($(( $(date +%s) - start ))s)" >> "$SUMMARY"
    done
}

echo "[$(date '+%F %T')] start: GPU=$GPU_ID TOTAL=$TOTAL SPLIT_MODE=$SPLIT_MODE PARALLEL=$PARALLEL WORKERS=$WORKERS CLAIM=$CLAIM OBJECTS=${OBJECTS[*]}" >> "$SUMMARY"
if [ "$WORKERS" -gt 1 ]; then
    JOBS=()
    for obj in "${OBJECTS[@]}"; do
        while read -r line; do JOBS+=("$line"); done < <(list_types "$obj")
    done
    for job in "${JOBS[@]}"; do
        while [ "$(jobs -rp | wc -l)" -ge "$WORKERS" ]; do wait -n; done
        if [ "$CLAIM" = "1" ]; then
            mkdir -p "$CLAIM_DIR"
            read -r c_obj c_t _ <<< "$job"
            mkdir "$CLAIM_DIR/${c_obj}__${c_t}" 2>/dev/null || continue
            echo "GPU$GPU_ID" > "$CLAIM_DIR/${c_obj}__${c_t}/gpu"
        fi
        gen_type $job &
        sleep 5
    done
    wait
    echo "[$(date '+%F %T')] all done" >> "$SUMMARY"
    exit 0
fi
echo "[$(date '+%F %T')] start: GPU=$GPU_ID TOTAL=$TOTAL SPLIT_MODE=$SPLIT_MODE PARALLEL=$PARALLEL GUIDANCE=$GUIDANCE OBJECTS=${OBJECTS[*]}" >> "$SUMMARY"
for obj in "${OBJECTS[@]}"; do
    if [ "$PARALLEL" = "1" ]; then
        gen_object "$obj" &
    else
        gen_object "$obj"
    fi
done
wait
echo "[$(date '+%F %T')] all done" >> "$SUMMARY"
