"""MVTec AD 원본에서 DefectFill 학습/생성용 split 폴더를 만든다 (파일 복사 없이 symlink).

논문 설정: 결함 종류마다 image-mask 쌍의 1/3로 학습하고, 나머지 2/3의 마스크로 생성한다.
split 규칙은 AnomalyDiffusion 평가 코드와 같다: test/<type>를 파일 이름순으로 정렬해 앞 len//3장이 학습용.
(평가 코드는 같은 규칙으로 앞 1/3을 빼고 나머지 2/3로 테스트하므로 학습/테스트가 겹치지 않는다.)

입력 (MVTec AD 원본):
    <mvtec>/<obj>/train/good/, <obj>/test/<type>/, <obj>/ground_truth/<type>/<name>_mask.png

출력 (train.py / inference.py 의 --data_layout flux_mvtec7):
    <out>/<obj>/train/good        -> <mvtec>/<obj>/train/good
    <out>/<obj>/train/<type>/     앞 1/3 결함 이미지 (학습용)
    <out>/<obj>/test/<type>/      나머지 2/3 결함 이미지
    <out>/<obj>/ground_truth/<type> -> <mvtec>/<obj>/ground_truth/<type> (전체 마스크)

사용법:
    python scripts/prepare_mvtec_split.py --mvtec ~/Data/mvtec --out ~/Data/mvtec_split
"""
import argparse
import os


def link(src, dst):
    if os.path.islink(dst) and os.readlink(dst) == src:
        return
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mvtec", required=True, help="MVTec AD 원본 루트")
    p.add_argument("--out", required=True, help="split 폴더를 만들 위치")
    p.add_argument("--objects", nargs="*", default=None, help="생략하면 모든 객체")
    args = p.parse_args()

    mvtec = os.path.abspath(os.path.expanduser(args.mvtec))
    out = os.path.abspath(os.path.expanduser(args.out))
    objects = args.objects or sorted(
        d for d in os.listdir(mvtec) if os.path.isdir(os.path.join(mvtec, d, "test")))

    for obj in objects:
        src_obj = os.path.join(mvtec, obj)
        dst_obj = os.path.join(out, obj)
        for sub in ("train", "test", "ground_truth"):
            os.makedirs(os.path.join(dst_obj, sub), exist_ok=True)
        link(os.path.join(src_obj, "train", "good"), os.path.join(dst_obj, "train", "good"))

        types = sorted(d for d in os.listdir(os.path.join(src_obj, "test"))
                       if d != "good" and os.path.isdir(os.path.join(src_obj, "test", d)))
        for t in types:
            files = sorted(f for f in os.listdir(os.path.join(src_obj, "test", t))
                           if f.lower().endswith((".png", ".jpg", ".jpeg")))
            n_train = len(files) // 3
            for split, chosen in (("train", files[:n_train]), ("test", files[n_train:])):
                d = os.path.join(dst_obj, split, t)
                os.makedirs(d, exist_ok=True)
                for f in chosen:
                    link(os.path.join(src_obj, "test", t, f), os.path.join(d, f))
            link(os.path.join(src_obj, "ground_truth", t), os.path.join(dst_obj, "ground_truth", t))
            print(f"{obj}/{t}: train {n_train}, test {len(files) - n_train}")


if __name__ == "__main__":
    main()
