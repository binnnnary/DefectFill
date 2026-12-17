#!/usr/bin/env bash
# final_queue.sh 진행 현황 (watch -n 60 bash scripts/status_final.sh)
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
Q="$PROJECT_DIR/outputs/eval/final_queue"
G="$PROJECT_DIR/outputs/generated/flux_mvtec7"
echo "===== 최종 큐 $(date '+%F %T') ====="
echo "완료 $(ls "$Q/done" 2>/dev/null | wc -l) / 44 작업, 실행 중: $(comm -23 <(ls "$Q/claims" | sort) <(ls "$Q/done" | sort) | tr '\n' ' ')"
n=0; for o in bottle hazelnut zipper; do c=$(find "$G/$o" -name '*_generated.png' 2>/dev/null | wc -l); n=$((n+c)); printf "%s:%s " "$o" "$c"; done
echo " | gs 7.5 생성 $n / 14000장"
echo; tail -n 12 "$Q/queue.log"
echo; for s in "$PROJECT_DIR"/outputs/eval/flux_mvtec7_gs*/downstream_*/*/summary.log; do
    d="$(dirname "$s")"; last="$(tail -n 1 "$s")"
    echo "$last" | grep -q "all done" && continue
    obj="$(basename "$d")"; ep=""
    echo "$last" | grep -q "start loc_train" && ep="(epoch $(grep -c '^Epoch' "$d/logs/loc_train_$obj.log" 2>/dev/null)/200)"
    echo "$last" | grep -q "start clf_train" && ep="(epoch $(grep -c '^Epoch' "$d/logs/clf_train_$obj.log" 2>/dev/null)/30)"
    echo "${d#$PROJECT_DIR/outputs/eval/}: $last $ep"
done
true
