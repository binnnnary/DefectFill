"""DefectFill 생성 결과를 AnomalyDiffusion 평가 코드(train/test-localization, train/test-classification)가
읽는 폴더 구조로 변환한다 (파일 복사 없이 symlink).

입력 (scripts/generate_objects.sh 출력):
    <gen_root>/<obj>/<type>/NNNN_generated.png, NNNN_mask.png, NNNN_original.png
    (<gen_root>/<obj>/ 아래에는 stdout_*.log 등 폴더가 아닌 파일도 섞여 있음)

출력 (AnomalyDiffusion unet_utils/data_loader.py 형식):
    <out_root>/<obj>/<type>/image/NNNN.png -> NNNN_generated.png
    <out_root>/<obj>/<type>/mask/NNNN.png  -> NNNN_mask.png
    <out_root>/<obj>/<type>/ori/NNNN.png   -> NNNN_original.png

주의: AnomalyDiffusion 로더는 os.listdir(<out_root>/<obj>)의 모든 항목을 결함 클래스로 보므로
      <out_root>/<obj>/ 아래에는 결함 종류 폴더만 둔다. 이미지/마스크는 sorted()로 짝을 맞추므로
      같은 NNNN 이름을 사용한다.

사용법:
    python scripts/prepare_anodiff_eval.py --gen_root outputs/generated/flux_mvtec7 \
        --out_root outputs/anodiff_format/flux_mvtec7 --objects bottle hazelnut zipper
"""
import argparse
import os
import re


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gen_root", default="outputs/generated/flux_mvtec7")
    p.add_argument("--out_root", default="outputs/anodiff_format/flux_mvtec7")
    p.add_argument("--objects", nargs="+", required=True)
    p.add_argument("--mvtec_path", default=os.path.expanduser("~/Data/mvtec"),
                   help="결함 종류가 MVTec test 폴더와 일치하는지 확인용")
    p.add_argument("--expect", type=int, default=1000, help="종류별 기대 장수 (부족하면 경고)")
    p.add_argument("--limit", type=int, default=None,
                   help="종류별 앞에서부터 N장만 사용 (예: 기존 1000장 중 0000~0099를 비교 기준으로 사용)")
    args = p.parse_args()

    pat = re.compile(r"^(\d+)_generated\.png$")
    for obj in args.objects:
        src_obj = os.path.join(args.gen_root, obj)
        types = sorted(d for d in os.listdir(src_obj) if os.path.isdir(os.path.join(src_obj, d)))
        test_types = sorted(d for d in os.listdir(os.path.join(args.mvtec_path, obj, "test")) if d != "good")
        if types != test_types:
            raise SystemExit(f"[{obj}] 결함 종류 불일치: generated={types} mvtec_test={test_types}")
        for t in types:
            src = os.path.join(src_obj, t)
            dst = os.path.join(args.out_root, obj, t)
            for sub in ("image", "mask", "ori"):
                os.makedirs(os.path.join(dst, sub), exist_ok=True)
            idxs = sorted(m.group(1) for f in os.listdir(src) if (m := pat.match(f)))
            if args.limit is not None:
                idxs = idxs[:args.limit]
            n = 0
            for i in idxs:
                pairs = {"image": f"{i}_generated.png", "mask": f"{i}_mask.png", "ori": f"{i}_original.png"}
                if not all(os.path.isfile(os.path.join(src, v)) for v in pairs.values()):
                    print(f"  skip incomplete {obj}/{t}/{i}")
                    continue
                for sub, fname in pairs.items():
                    link = os.path.join(dst, sub, f"{i}.png")
                    target = os.path.abspath(os.path.join(src, fname))
                    # 이미 같은 대상을 가리키면 그대로 둠 (다른 평가가 같은 폴더를 읽는 중일 수 있음)
                    if os.path.islink(link) and os.readlink(link) == target:
                        continue
                    if os.path.islink(link) or os.path.exists(link):
                        os.remove(link)
                    os.symlink(target, link)
                n += 1
            warn = "" if n >= args.expect else f"  (경고: {args.expect}장 미만)"
            print(f"{obj}/{t}: {n} pairs{warn}")


if __name__ == "__main__":
    main()
