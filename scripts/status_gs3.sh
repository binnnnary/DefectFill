#!/usr/bin/env bash
# gs 3.0 생성/평가 현황 요약 (tmux 창에서 watch로 사용)
# 사용법: watch -n 60 bash scripts/status_gs3.sh
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
GEN="$PROJECT_DIR/outputs/generated/flux_mvtec7_gs3.0"
EV="$PROJECT_DIR/outputs/eval/flux_mvtec7_gs3.0"
DATA_DIR="${DATA_DIR:-$HOME/multi_defect/FLUX_mvtec7}"

echo "===== 생성 (gs 3.0, GPU 0·1) $(date '+%F %T') ====="
total=0; done_t=0; line=""
for o in hazelnut zipper capsule carpet leather pill tile toothbrush wood; do
    for d in "$DATA_DIR/$o"/train/*/; do
        t="$(basename "$d")"; [ "$t" = "good" ] && continue
        n=$(ls "$GEN/$o/$t"/*_generated.png 2>/dev/null | wc -l)
        total=$((total + n)); [ "$n" -ge 1000 ] && done_t=$((done_t + 1))
        [ "$n" -gt 0 ] && [ "$n" -lt 1000 ] && line="$line $o/$t:$n"
    done
done
echo "총 $total / 44000장, 완료 종류 $done_t / 44"
echo "진행 중:$line"
echo "최근 60분: $(find "$GEN" -name '*_generated.png' -mmin -60 | wc -l)장"

echo
echo "===== 평가 (GPU 2·3) ====="
[ -f "$EV/pipeline.log" ] && grep -v "pairs$" "$EV/pipeline.log" | tail -n 8
for s in "$EV"/downstream_real/*/summary.log; do
    [ -f "$s" ] || continue
    obj="$(basename "$(dirname "$s")")"
    last="$(tail -n 1 "$s")"
    ep=""
    if echo "$last" | grep -q "start loc_train"; then
        ep="(epoch $(grep -c '^Epoch' "$(dirname "$s")/logs/loc_train_$obj.log" 2>/dev/null)/200)"
    elif echo "$last" | grep -q "start clf_train"; then
        ep="(epoch $(grep -c '^Epoch' "$(dirname "$s")/logs/clf_train_$obj.log" 2>/dev/null)/30)"
    fi
    echo "downstream $obj: $last $ep"
done
[ -f "$EV/quality_cal/summary.log" ] && echo "quality_cal: $(tail -n 1 "$EV/quality_cal/summary.log")"
[ -d "$EV/quality_evaluate_py/logs" ] && echo "evaluate.py: $(ls "$EV/quality_evaluate_py/logs" | wc -l) / 29 종류"
true
