import argparse
import json
import os
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

from data_loader import find_mask_path, get_defect_dirs, get_good_dir, list_images, split_defect_files
from model import DefectFillModel
from utils import compute_spatial_lpips_batch, load_checkpoint

IMAGE_SIZE = 512


def count_available_resources(data_dir, object_class, defect_type):
    """
    [논문 반영] 생성에 쓰는 자원 (MVTec AD 원본 구조, Sec. 4)
      정상 이미지:   <obj>/train/good
      생성용 마스크: <obj>/ground_truth/<type> 중 학습에 쓰지 않은 나머지 2/3
    split 규칙은 학습과 같은 data_loader.split_defect_files (파일명순 앞 N//3 = 학습).

    Returns:
        (num_good_images, num_masks, good_dir, mask_dir, mask_files)
    """
    good_dir = get_good_dir(data_dir, object_class)
    img_dir, mask_dir = get_defect_dirs(data_dir, object_class, defect_type)
    num_good = len(list_images(good_dir))
    if not os.path.isdir(mask_dir):
        return num_good, 0, good_dir, None, []

    defect_files = list_images(img_dir)
    train_files, heldout_files = split_defect_files(defect_files)
    found = (find_mask_path(mask_dir, f) for f in heldout_files)
    mask_files = sorted(os.path.basename(p) for p in found if p is not None)
    print(f"[mvtec] {object_class}/{defect_type}: defects={len(defect_files)}, train={len(train_files)}, "
          f"held-out masks={len(mask_files)}, good={num_good}")
    return num_good, len(mask_files), good_dir, mask_dir, mask_files


def calculate_generation_plan(num_good_images, num_masks, target_total=100):
    """출력 번호 k마다 (정상 이미지 k % N_good, 마스크 k % N_mask, k)를 배정"""
    if num_good_images == 0 or num_masks == 0:
        return []
    return [(k % num_good_images, k % num_masks, k) for k in range(target_total)]


def load_pair(image_path, mask_path, device, dtype):
    """
    정상 이미지와 마스크를 512x512 텐서로 로드.
    이미지는 [-1, 1], 마스크는 {0, 1} 이진값. 마스크 크기가 다르면 먼저 이미지 크기에 맞춤.
    """
    image = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L"))

    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    # [논문 반영] 정상 이미지와 마스크 전체를 512로 resize
    interp = cv2.INTER_AREA if image.shape[0] > IMAGE_SIZE else cv2.INTER_CUBIC
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interp)
    mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)

    to_tensor = transforms.ToTensor()
    image_t = transforms.Normalize([0.5] * 3, [0.5] * 3)(to_tensor(image)).unsqueeze(0).to(device, dtype=dtype)
    mask_t = to_tensor(mask).unsqueeze(0).to(device, dtype=dtype)
    return image_t, (mask_t > 0.5).to(dtype)


def generate_with_lfs(model, clean_image, mask, object_class, num_samples=8, steps=50,
                      guidance_scale=7.5, batch_size=4, seed_offset=0):
    """
    같은 (이미지, 마스크)로 num_samples개를 생성한 뒤 Low-Fidelity Selection:
    마스크 안 LPIPS가 가장 큰 샘플을 고름 (Sec. 3.3).
    batch마다 generator seed = seed_offset + 그 batch의 첫 샘플 번호.

    Returns:
        (선택된 샘플 [3, H, W] (범위 [-1, 1]), 그 LPIPS 값)
    """
    device = clean_image.device
    # 학습과 같은 프롬프트 ("_"는 공백으로: metal_nut → "A metal nut with sks")
    prompt = f"A {object_class.replace('_', ' ')} with {model.placeholder_token}"
    print(f"Using prompt: '{prompt}'")
    print(f"Generating {num_samples} samples (batch_size={batch_size}, steps={steps})")

    height, width = clean_image.shape[-2:]
    starts = list(range(0, num_samples, batch_size))
    chunks = []
    for n, start in enumerate(starts, 1):
        count = min(batch_size, num_samples - start)
        print(f"Batch {n}/{len(starts)}: Generating samples {start + 1}-{start + count}")
        generator = torch.Generator(device=device).manual_seed(seed_offset + start)
        out = model.generate(image=clean_image.repeat(count, 1, 1, 1), mask=mask.repeat(count, 1, 1, 1),
                             prompt=prompt, num_inference_steps=steps, guidance_scale=guidance_scale,
                             generator=generator)
        chunks.append(out * 2.0 - 1.0)  # generate는 [0, 1] → LPIPS용 [-1, 1]

    samples = torch.cat(chunks, dim=0)
    if samples.shape[-2:] != (height, width):
        samples = F.interpolate(samples, size=(height, width), mode='bilinear')
    if mask.shape[-2:] != samples.shape[-2:]:
        mask = F.interpolate(mask, size=samples.shape[-2:], mode='bilinear')

    print("Selecting best sample based on LPIPS...")
    scores = compute_spatial_lpips_batch(model.lpips_model, clean_image, samples, mask, smooth_boundary=True)
    best = scores.argmax()
    best_score = scores[best].item()
    print(f"Best sample selected: #{best + 1} (LPIPS: {best_score:.4f})")
    return samples[best].clone(), best_score


def build_model(args, device, dtype):
    model = DefectFillModel(device=device, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                            placeholder_token=args.placeholder_token,  # 학습과 같은 [V*] 토큰
                            torch_dtype=dtype)
    model.pipeline.vae.to(dtype=dtype)
    if args.checkpoint:
        load_checkpoint(model, None, args.checkpoint)
        print(f"Loaded checkpoint from {args.checkpoint}")
    model.pipeline.unet.eval()
    model.pipeline.text_encoder.eval()
    return model


def inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"Device: {device}, dtype: {dtype}, TF32: enabled")

    model = build_model(args, device, dtype)
    os.makedirs(args.output_dir, exist_ok=True)
    log = {
        "timestamp": datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        "checkpoint": args.checkpoint,
        "object_class": args.object_class,
        "defect_type": args.defect_type,
        "results": [],
    }

    if args.total_images > 0 and args.data_dir and args.defect_type:
        print(f"\n{'=' * 60}\nDynamic Generation Mode Activated\n{'=' * 60}")
        num_good, num_masks, good_dir, mask_dir, mask_files = count_available_resources(
            args.data_dir, args.object_class, args.defect_type)
        print(f"Masks for generation (held-out 2/3): {num_masks}")
        if num_good == 0 or num_masks == 0:
            print("Error: Missing images or masks.")
            return

        plan = calculate_generation_plan(num_good, num_masks, args.total_images)
        good_files = list_images(good_dir)
        out_dir = os.path.join(args.output_dir, args.defect_type)
        os.makedirs(out_dir, exist_ok=True)

        # 결과는 output_idx(→ seed)로만 결정되므로 순서를 바꾸거나 나눠 생성해도 같은 이미지가 나옴
        if args.reverse_order:      # 정순으로 도는 다른 프로세스를 뒤에서부터 돕기
            plan = plan[::-1]
        if args.num_shards > 1:     # 여러 프로세스/GPU로 한 종류를 나눠 생성
            plan = plan[args.shard_id::args.num_shards]

        for good_idx, mask_idx, k in tqdm(plan, desc=f"Generating {args.defect_type}"):
            good_path = os.path.join(good_dir, good_files[good_idx])
            mask_path = os.path.join(mask_dir, mask_files[mask_idx])
            print(f"\n[{k + 1}/{len(plan)}] Processing: {good_files[good_idx]}")

            stem = os.path.join(out_dir, f"{k:04d}")
            if args.skip_existing and os.path.exists(f"{stem}_generated.png"):
                continue

            image_t, mask_t = load_pair(good_path, mask_path, device, dtype)
            with torch.no_grad():
                result, score = generate_with_lfs(
                    model, image_t, mask_t, args.object_class,
                    num_samples=args.num_samples, steps=args.steps, guidance_scale=args.guidance_scale,
                    batch_size=args.batch_size, seed_offset=args.seed + k * args.num_samples)

            # 생성 결과와 함께 512로 resize된 마스크·원본도 저장
            save_image((result.float() + 1) / 2, f"{stem}_generated.png")
            save_image(mask_t.float(), f"{stem}_mask.png")
            save_image((image_t.float() + 1) / 2, f"{stem}_original.png")
            log["results"].append({"output_idx": k, "input_image": good_path, "mask": mask_path, "lpips_score": score})

            if k % 10 == 0:
                torch.cuda.empty_cache()

    # 결함 종류별로 로그 파일을 따로 둠 (같은 output_dir에서 덮어쓰지 않도록)
    log_path = os.path.join(args.output_dir,
                            f"inference_log_{args.defect_type}.json" if args.defect_type else "inference_log.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=4)
    print(f"\nInference log saved to: {log_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Inference with DefectFill model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--output_dir", type=str, default="./generated", help="Output directory")
    parser.add_argument("--object_class", type=str, required=True, help="Object class")
    parser.add_argument("--defect_type", type=str, help="Defect type (e.g., 'cracks')")
    parser.add_argument("--data_dir", type=str, help="Dataset root for dynamic generation")
    parser.add_argument("--num_samples", type=int, default=8, help="Samples per image (for LPIPS selection)")
    parser.add_argument("--steps", type=int, default=50, help="Diffusion steps")
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--total_images", type=int, default=100, help="Total synthetic images to create")
    parser.add_argument("--batch_size", type=int, default=4, help="Parallel generation batch size")
    parser.add_argument("--lora_rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--placeholder_token", type=str, default="sks", help="[V*] token (학습과 동일하게)")
    parser.add_argument("--seed", type=int, default=0, help="생성 seed 기준값")
    parser.add_argument("--skip_existing", action="store_true", help="이미 생성된 출력은 건너뜀 (이어서 생성)")
    parser.add_argument("--reverse_order", action="store_true", help="생성 계획을 역순으로 처리 (정순 프로세스와 같은 종류를 나눠 생성할 때)")
    parser.add_argument("--num_shards", type=int, default=1, help="생성 계획을 나눌 샤드 수")
    parser.add_argument("--shard_id", type=int, default=0, help="처리할 샤드 번호 (0 ~ num_shards-1)")
    return parser.parse_args()


if __name__ == "__main__":
    inference(parse_args())
