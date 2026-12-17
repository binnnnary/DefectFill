#!/usr/bin/env bash
# 최종 결과물의 빠진 부분을 작업 큐로 실행 (GPU 0·1, GPU당 프로세스 2개)
#   gs 7.5 : bottle/hazelnut/zipper 1000장 생성 + 10개 객체 평가 (GT 포함/미포함 다운스트림, cal 품질, evaluate.py)
#   gs 3.0 : pill/tile/toothbrush/wood의 GT 포함 다운스트림, 9개 객체의 GT 미포함 다운스트림, 4개 객체 품질
#   gs 1.0 : bottle 100장 비교용 sweep(gs 1.0/3.0/7.5)에 evaluate.py 품질 추가
# 워커는 목록 순서대로 아직 안 잡힌 작업 중 선행 작업이 끝난 것을 mkdir로 잡아 실행 (우선순위 = 목록 순서)
# 출력: outputs/eval/flux_mvtec7_gs7.5/, outputs/eval/flux_mvtec7_gs3.0/, outputs/eval/bottle_gs_sweep/
#   downstream_real/<obj>/ : GT 포함 (실제 학습 결함 이미지 + 마스크 추가, evaluation/anodiff_real)
#   downstream_gen/<obj>/  : GT 미포함 (생성 이미지만, evaluation/anodiff)
#   quality_cal*/          : evaluation/cal_kid_edit.py, cal_ic_lpips.py (KID all/heldout, IC-LPIPS)
#   quality_evaluate_py/   : evaluate.py (KID, IC-LPIPS clustered)
# 큐 상태: outputs/eval/final_queue/ (claims/, done/, queue.log)
# 사용법: WORKER_GPUS="0 1 0 1" bash scripts/final_queue.sh
set -u
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
PY="$PROJECT_DIR/.venv/bin/python"
export MVTEC="$PROJECT_DIR/outputs/mvtec_real"
DATA_DIR="${DATA_DIR:-$HOME/multi_defect/FLUX_mvtec7}"
CKPT_ROOT="$PROJECT_DIR/outputs/flux_mvtec7"
Q="$PROJECT_DIR/outputs/eval/final_queue"
mkdir -p "$Q/claims" "$Q/done"
QLOG="$Q/queue.log"
WORKER_GPUS=(${WORKER_GPUS:-0 1 0 1})
GEN_SHARDS=4
OBJ10="bottle hazelnut zipper capsule carpet leather pill tile toothbrush wood"
OBJ7="capsule carpet leather pill tile toothbrush wood"
BHZ="bottle hazelnut zipper"
NEW4="pill tile toothbrush wood"

cfg() {  # cfg <gs3|gs75> : GEN_ROOT, DATA_ROOT, ROOT 설정
    case "$1" in
        gs3)  GEN_ROOT="$PROJECT_DIR/outputs/generated/flux_mvtec7_gs3.0"
              DATA_ROOT="$PROJECT_DIR/outputs/anodiff_format/flux_mvtec7_gs3.0"
              ROOT="$PROJECT_DIR/outputs/eval/flux_mvtec7_gs3.0"; CFG_NAME=gs3.0 ;;
        gs75) GEN_ROOT="$PROJECT_DIR/outputs/generated/flux_mvtec7"
              DATA_ROOT="$PROJECT_DIR/outputs/anodiff_format/flux_mvtec7"
              ROOT="$PROJECT_DIR/outputs/eval/flux_mvtec7_gs7.5"; CFG_NAME=gs7.5 ;;
    esac
    export GEN_ROOT DATA_ROOT
}

prepare() {  # prepare <cfg> <obj...>
    cfg "$1"; shift
    mkdir -p "$ROOT"
    "$PY" scripts/prepare_anodiff_eval.py --gen_root "$GEN_ROOT" --out_root "$DATA_ROOT" \
        --mvtec_path "$MVTEC" --objects "$@" >> "$ROOT/prepare.log" 2>&1
}

evaluate_py() {  # evaluate_py <gpu> <gen_root> <out_dir> <config_name> <obj...>
    local g="$1" gen="$2" ev="$3" cname="$4"; shift 4
    mkdir -p "$ev/logs"
    for obj in "$@"; do
        local ctype=object
        case "$obj" in carpet|grid|leather|tile|wood) ctype=texture ;; esac
        for d in "$gen/$obj"/*/; do
            local t; t="$(basename "$d")"
            [ "$t" = logs ] && continue
            CUDA_VISIBLE_DEVICES="$g" "$PY" evaluate.py \
                --generated_dir "$gen/$obj/$t" --real_dir "$MVTEC/$obj/test/$t" \
                --output_csv "$ev/$obj.csv" --class_name "$obj/$t" --config_name "$cname" \
                --category_type "$ctype" --ic_lpips_mode clustered > "$ev/logs/${obj}_$t.log" 2>&1
        done
    done
}

# ---- 작업 목록: "이름|선행작업(쉼표)" (순서 = 우선순위) ----
TASKS=()
TASKS+=("gen75_0|" "gen75_1|")
for o in $NEW4; do TASKS+=("gs3_real_$o|"); done
TASKS+=("gs3_qcal_new4|" "gs3_evpy_new4|" "sweep_evpy|")
for o in hazelnut zipper capsule carpet leather $NEW4; do TASKS+=("gs3_gen_$o|"); done
TASKS+=("gen75_2|" "gen75_3|")
TASKS+=("gs75_evpy_obj7|")
for o in $OBJ7; do TASKS+=("gs75_real_$o|" "gs75_gen_$o|"); done
TASKS+=("prep75_bhz|gen75_0,gen75_1,gen75_2,gen75_3")
TASKS+=("gs75_qcal|prep75_bhz" "gs75_evpy_bhz|prep75_bhz")
for o in $BHZ; do TASKS+=("gs75_real_$o|prep75_bhz" "gs75_gen_$o|prep75_bhz"); done

run_task() {  # run_task <name> <gpu>
    local name="$1" g="$2"
    case "$name" in
        gen75_*)
            local k="${name#gen75_}" out="$PROJECT_DIR/outputs/generated/flux_mvtec7"
            for obj in $BHZ; do
                mkdir -p "$out/logs/$obj"
                for d in "$DATA_DIR/$obj"/train/*/; do
                    local t; t="$(basename "$d")"; [ "$t" = good ] && continue
                    CUDA_VISIBLE_DEVICES="$g" "$PY" inference.py \
                        --checkpoint "$CKPT_ROOT/$obj/$t/checkpoints/checkpoint_final.pt" \
                        --object_class "$obj" --defect_type "$t" \
                        --data_dir "$DATA_DIR" --data_layout flux_mvtec7 --mask_split heldout \
                        --output_dir "$out/$obj" --total_images 1000 \
                        --num_samples 8 --steps 50 --seed 0 --guidance_scale 7.5 \
                        --skip_existing --num_shards "$GEN_SHARDS" --shard_id "$k" \
                        >> "$out/logs/$obj/stdout_${t}_shard$k.log" 2>&1 || return 1
                done
            done ;;
        prep75_bhz) prepare gs75 $BHZ ;;
        gs3_real_*|gs75_real_*|gs3_gen_*|gs75_gen_*)
            local c="${name%%_*}" rest="${name#*_}"; local mode="${rest%%_*}" obj="${rest#*_}"
            cfg "$c"
            if [ "$mode" = real ]; then
                SKIP_PREPARE=1 ANODIFF_DIR="$PROJECT_DIR/evaluation/anodiff_real" \
                LOC_EXTRA_ARGS="--max_per_class 1000 --gen_index random --loc_length 1000 --add_real_train" \
                CLF_EXTRA_ARGS="--max_per_class 1000 --add_real_train" \
                EVAL_ROOT="$ROOT/downstream_real/$obj" bash scripts/eval_anodiff.sh "$g" "$obj"
            else
                SKIP_PREPARE=1 ANODIFF_DIR="$PROJECT_DIR/evaluation/anodiff" \
                EVAL_ROOT="$ROOT/downstream_gen/$obj" bash scripts/eval_anodiff.sh "$g" "$obj"
            fi ;;
        gs3_qcal_new4) cfg gs3; SKIP_PREPARE=1 OUT="$ROOT/quality_cal_new4" bash scripts/eval_quality.sh "$g" $NEW4 ;;
        gs75_qcal)     cfg gs75; SKIP_PREPARE=1 OUT="$ROOT/quality_cal" bash scripts/eval_quality.sh "$g" $OBJ10 ;;
        gs3_evpy_new4) cfg gs3;  evaluate_py "$g" "$GEN_ROOT" "$ROOT/quality_evaluate_py" "$CFG_NAME" $NEW4 ;;
        gs75_evpy_obj7) cfg gs75; evaluate_py "$g" "$GEN_ROOT" "$ROOT/quality_evaluate_py" "$CFG_NAME" $OBJ7 ;;
        gs75_evpy_bhz)  cfg gs75; evaluate_py "$g" "$GEN_ROOT" "$ROOT/quality_evaluate_py" "$CFG_NAME" $BHZ ;;
        sweep_evpy)
            for s in 1.0 3.0 7.5; do
                evaluate_py "$g" "$PROJECT_DIR/outputs/generated/bottle_gs/gs$s" \
                    "$PROJECT_DIR/outputs/eval/bottle_gs_sweep/quality_evaluate_py/gs$s" "gs$s" bottle
            done ;;
        *) echo "unknown task $name"; return 1 ;;
    esac
}

worker() {  # worker <id> <gpu>
    local w="$1" g="$2"
    while true; do
        local left=0 ran=0
        for entry in "${TASKS[@]}"; do
            local name="${entry%%|*}" deps="${entry#*|}"
            [ -e "$Q/done/$name" ] && continue
            [ -d "$Q/claims/$name" ] && continue
            left=1
            local ok=1
            for dpd in ${deps//,/ }; do [ -e "$Q/done/$dpd" ] || ok=0; done
            [ "$ok" = 1 ] || continue
            mkdir "$Q/claims/$name" 2>/dev/null || continue
            echo "[$(date '+%F %T')] start $name (W$w GPU$g)" >> "$QLOG"
            local st; st=$(date +%s)
            run_task "$name" "$g"; local rc=$?
            echo "$rc" > "$Q/done/$name"
            echo "[$(date '+%F %T')] end $name exit=$rc ($(( ($(date +%s) - st) / 60 ))min, W$w GPU$g)" >> "$QLOG"
            ran=1; break
        done
        [ "$left" = 0 ] && break
        [ "$ran" = 0 ] && sleep 120
    done
    echo "[$(date '+%F %T')] worker W$w exit" >> "$QLOG"
}

echo "[$(date '+%F %T')] queue start: WORKER_GPUS=${WORKER_GPUS[*]} tasks=${#TASKS[@]}" >> "$QLOG"
# 생성이 끝난 객체의 symlink를 한 번만 준비 (bottle/hazelnut/zipper gs 7.5는 생성 후 prep75_bhz에서)
prepare gs3 $OBJ10 || { echo "prepare gs3 failed" >> "$QLOG"; exit 1; }
prepare gs75 $OBJ7 || { echo "prepare gs75 failed" >> "$QLOG"; exit 1; }
# gs 3.0 bottle GT 미포함 결과는 이미 있음 (같은 이미지, outputs/anodiff_eval/bottle_gs3_n1000) -> 링크로 연결
mkdir -p "$PROJECT_DIR/outputs/eval/flux_mvtec7_gs3.0/downstream_gen"
[ -e "$PROJECT_DIR/outputs/eval/flux_mvtec7_gs3.0/downstream_gen/bottle" ] || \
    ln -s "$PROJECT_DIR/outputs/anodiff_eval/bottle_gs3_n1000" "$PROJECT_DIR/outputs/eval/flux_mvtec7_gs3.0/downstream_gen/bottle"
for i in "${!WORKER_GPUS[@]}"; do
    worker "$i" "${WORKER_GPUS[$i]}" &
    sleep 5
done
wait
echo "[$(date '+%F %T')] all done" >> "$QLOG"
