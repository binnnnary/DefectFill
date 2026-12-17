#!/usr/bin/env bash
# 여러 GPU 슬롯이 생성 계획을 샤드로 나눠 생성 (모든 슬롯이 같은 양을 맡아 거의 동시에 끝남)
# 각 슬롯 k는 대상 객체의 모든 결함 종류에 대해 inference.py --num_shards N --shard_id k 를 순서대로 실행
# 계획/seed가 output_idx로 결정되므로 결과는 한 프로세스로 생성한 것과 동일. --skip_existing으로 이어서 생성 가능
# 사용법: GPUS="0 0 1 1 2 2 2 3 3 3" GS=7.5 bash scripts/generate_sharded.sh <OUT_ROOT> <TOTAL_PER_TYPE> <obj1> [obj2 ...]
#   GPUS: 슬롯별 GPU 번호 (같은 번호를 여러 번 쓰면 그 GPU에 프로세스 여러 개)
#   GS  : guidance scale (기본 7.5 = inference.py 기본값)
set -u

OUT_ROOT="$1"; TOTAL="$2"; shift 2
OBJECTS=("$@")
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"
DATA_DIR="${DATA_DIR:-$HOME/multi_defect/FLUX_mvtec7}"
CKPT_ROOT="${CKPT_ROOT:-$PROJECT_DIR/outputs/flux_mvtec7}"
GPUS=(${GPUS:-0 0 1 1 2 2 2 3 3 3})
GS="${GS:-7.5}"
N=${#GPUS[@]}
mkdir -p "$OUT_ROOT"
SUMMARY="$OUT_ROOT/summary.log"

slot() {
    local k="$1" g="$2"
    for obj in "${OBJECTS[@]}"; do
        for d in "$DATA_DIR/$obj"/train/*/; do
            local t; t="$(basename "$d")"
            [ "$t" = "good" ] && continue
            mkdir -p "$OUT_ROOT/logs/$obj"
            CUDA_VISIBLE_DEVICES="$g" "$PYTHON" "$PROJECT_DIR/inference.py" \
                --checkpoint "$CKPT_ROOT/$obj/$t/checkpoints/checkpoint_final.pt" \
                --object_class "$obj" --defect_type "$t" \
                --data_dir "$DATA_DIR" --data_layout flux_mvtec7 --mask_split heldout \
                --output_dir "$OUT_ROOT/$obj" --total_images "$TOTAL" \
                --num_samples 8 --steps 50 --seed 0 --guidance_scale "$GS" \
                --skip_existing --num_shards "$N" --shard_id "$k" \
                >> "$OUT_ROOT/logs/$obj/stdout_${t}_shard$k.log" 2>&1
            echo "[$(date '+%F %T')] end $obj/$t shard=$k GPU=$g exit=$?" >> "$SUMMARY"
        done
    done
}

echo "[$(date '+%F %T')] start: GS=$GS TOTAL=$TOTAL GPUS=${GPUS[*]} OBJECTS=${OBJECTS[*]}" >> "$SUMMARY"
for k in "${!GPUS[@]}"; do
    slot "$k" "${GPUS[$k]}" &
    sleep 3
done
wait
echo "[$(date '+%F %T')] all done" >> "$SUMMARY"
