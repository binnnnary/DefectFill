#!/usr/bin/env bash
# guidance scale(CFG) 비교: 같은 (정상 이미지, 마스크, seed)로 gs만 바꿔 소량 생성 → KID / IC-LPIPS 측정
# 사용법: bash scripts/compare_guidance.sh <GPU_ID> <GS> <N_PER_TYPE> <obj1> [obj2 ...]
#   GS=baseline 이면 생성 없이 기존 출력(outputs/generated/flux_mvtec7, gs 7.5)의 앞 N장으로 측정만 함
# 출력: outputs/guidance_compare/gs<GS>/{generated,anodiff_format,quality}
set -u
GPU_ID="$1"; GS="$2"; N="$3"; shift 3
OBJECTS=("$@")
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$PROJECT_DIR/outputs/guidance_compare/gs$GS"
mkdir -p "$ROOT"
if [ "$GS" = "baseline" ]; then
    GEN="$PROJECT_DIR/outputs/generated/flux_mvtec7"
else
    GEN="$ROOT/generated"
    SPLIT_MODE=per_type GUIDANCE="$GS" OUT_ROOT="$GEN" \
        bash "$PROJECT_DIR/scripts/generate_objects.sh" "$GPU_ID" "$N" "${OBJECTS[@]}"
fi
PREP_LIMIT="$N" GEN_ROOT="$GEN" DATA_ROOT="$ROOT/anodiff_format" OUT="$ROOT/quality" \
    bash "$PROJECT_DIR/scripts/eval_quality.sh" "$GPU_ID" "${OBJECTS[@]}"
