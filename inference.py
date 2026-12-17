import os
import json
import cv2
import torch
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from datetime import datetime
from model import DefectFillModel
from utils import load_checkpoint, compute_spatial_lpips_batch
from data_loader import (list_images, get_good_dir, get_defect_dirs,
                         split_defect_files, find_mask_path)
from torchvision.utils import save_image
from torchvision import transforms


def count_available_resources(data_dir, object_class, defect_type):
    """
    [논문 반영] 생성 자원 (MVTec AD 원본 구조)
      정상 이미지:   <obj>/train/good
      생성용 마스크: <obj>/ground_truth/<type> 중 학습에 쓰지 않은 나머지 2/3 (논문 Sec. 4)
    split은 학습과 같은 data_loader.split_defect_files(파일명순 앞 N//3 학습)를 사용.

    Returns:
        (num_good_images, num_masks, good_dir, mask_dir, mask_files)
    """
    good_dir = get_good_dir(data_dir, object_class)
    img_dir, mask_dir = get_defect_dirs(data_dir, object_class, defect_type)
    num_good_images = len(list_images(good_dir))
    if not os.path.isdir(mask_dir):
        return num_good_images, 0, good_dir, None, []

    img_files = list_images(img_dir)
    train_files, heldout_files = split_defect_files(img_files)
    mask_files = []
    for f in heldout_files:
        p = find_mask_path(mask_dir, f)
        if p is not None:
            mask_files.append(os.path.basename(p))
    mask_files = sorted(mask_files)
    print(f"[mvtec] {object_class}/{defect_type}: defects={len(img_files)}, train={len(train_files)}, "
          f"held-out masks={len(mask_files)}, good={num_good_images}")
    return num_good_images, len(mask_files), good_dir, mask_dir, mask_files


def calculate_generation_plan(num_good_images, num_masks, target_total=100):
    """Calculates a combination plan of good images and masks to reach the target total."""
    if num_good_images == 0 or num_masks == 0:
        return []
    
    generation_plan = []
    output_idx = 0
    
    # Loop through good images and masks until target count is met
    while output_idx < target_total:
        for mask_idx in range(num_masks):
            if output_idx >= target_total:
                break
            good_idx = output_idx % num_good_images  # Cycle through good images
            generation_plan.append((good_idx, mask_idx, output_idx))
            output_idx += 1
    
    return generation_plan


def inference(args):
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ========== Unified FP16 Precision Configuration ==========
    dtype = torch.float16
    
    # Enable TF32 acceleration (Ampere+ architectures: RTX 30/40/50 series)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"Device: {device}, dtype: {dtype}, TF32: enabled")
    
    # Initialize model
    model = DefectFillModel(
        device=device,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        placeholder_token=args.placeholder_token,  # [논문 반영] 학습과 같은 [V*] 토큰
        torch_dtype=dtype
    )
    
    # Ensure VAE is also in FP16 to save VRAM
    model.pipeline.vae.to(dtype=dtype)
    
    # Load checkpoint
    if args.checkpoint:
        load_checkpoint(model, None, args.checkpoint)
        print(f"Loaded checkpoint from {args.checkpoint}")
    
    # Set to evaluation mode
    model.pipeline.unet.eval()
    model.pipeline.text_encoder.eval()
    
    def fixed_inference_batch(model, clean_image, mask, object_class,
                              num_samples=8, steps=50, guidance_scale=7.5, 
                              batch_size=4, seed_offset=0):
        """
        Performs inference using the custom model.generate() method.
        Ensures consistency between training and inference phases.
        """
        # [초안] prompt = f"A {object_class} with {model.placeholder_token}"
        # 학습과 동일하게 객체 이름의 "_"는 공백으로 (예: metal_nut → "A metal nut with sks")
        prompt = f"A {object_class.replace('_', ' ')} with {model.placeholder_token}"
        
        print(f"Using prompt: '{prompt}'")
        print(f"Generating {num_samples} samples (batch_size={batch_size}, steps={steps})")
        
        _, _, h_input, w_input = clean_image.shape
        
        # ========== Phase 1: Batch Sample Generation ==========
        all_samples = []
        num_batches = (num_samples + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, num_samples)
            current_batch_size = end_idx - start_idx
            
            print(f"Batch {batch_idx+1}/{num_batches}: Generating samples {start_idx+1}-{end_idx}")
            
            batch_clean = clean_image.repeat(current_batch_size, 1, 1, 1)
            batch_mask = mask.repeat(current_batch_size, 1, 1, 1)
            
            # Use deterministic seed per sample for reproducibility
            # [초안] generator = torch.Generator(device=device).manual_seed(start_idx)
            # → 모든 출력 이미지가 같은 seed(0, 4)를 써서 초기 noise가 동일 → 다양성 저하
            # 출력 이미지마다 다른 seed 사용 (seed_offset = seed + output_idx * num_samples)
            generator = torch.Generator(device=device).manual_seed(seed_offset + start_idx)
            
            # Consistent with training: 9-channel input + CFG + iterative bg preservation
            batch_samples = model.generate(
                image=batch_clean,
                mask=batch_mask,
                prompt=prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )
            
            # Convert back to [-1, 1] range for LPIPS (generate returns [0, 1])
            batch_samples_model_format = (batch_samples * 2.0) - 1.0
            all_samples.append(batch_samples_model_format)
        
        samples_model_format = torch.cat(all_samples, dim=0)
        
        if samples_model_format.shape[-2:] != (h_input, w_input):
            samples_model_format = torch.nn.functional.interpolate(
                samples_model_format, size=(h_input, w_input), mode='bilinear'
            )
        
        # ========== Phase 2: Batch LPIPS Selection ==========
        mask_resized = mask if mask.shape[-2:] == samples_model_format.shape[-2:] else \
                       torch.nn.functional.interpolate(mask, size=samples_model_format.shape[-2:], mode='bilinear')
        
        print(f"Selecting best sample based on LPIPS...")
        lpips_scores = compute_spatial_lpips_batch(
            model.lpips_model, clean_image, samples_model_format, mask_resized, smooth_boundary=True
        )
        
        best_idx = lpips_scores.argmax()
        best_score = lpips_scores[best_idx].item()
        best_sample = samples_model_format[best_idx].clone()
        
        print(f"Best sample selected: #{best_idx+1} (LPIPS: {best_score:.4f})")
        
        del all_samples, samples_model_format, lpips_scores
        return best_sample, best_score

    batch_size = args.batch_size if hasattr(args, 'batch_size') else 4
    os.makedirs(args.output_dir, exist_ok=True)
    
    inference_log = {
        "timestamp": datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        "checkpoint": args.checkpoint,
        "object_class": args.object_class,
        "defect_type": args.defect_type,
        "results": []
    }
    
    # Mode A: Dynamic Dataset Generation
    if args.total_images > 0 and args.data_dir and args.defect_type:
        print(f"\n{'='*60}\nDynamic Generation Mode Activated\n{'='*60}")
        # [초안] num_good, num_masks, good_dir, mask_dir = count_available_resources(args.data_dir, args.object_class, args.defect_type)
        num_good, num_masks, good_dir, mask_dir, split_mask_files = count_available_resources(
            args.data_dir, args.object_class, args.defect_type
        )
        print(f"Masks for generation (held-out 2/3): {num_masks}")
        
        if num_good == 0 or num_masks == 0:
            print("Error: Missing images or masks.")
            return
            
        generation_plan = calculate_generation_plan(num_good, num_masks, args.total_images)
        good_files = list_images(good_dir)
        # [초안] mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])
        mask_files = split_mask_files
        
        defect_output_dir = os.path.join(args.output_dir, args.defect_type)
        os.makedirs(defect_output_dir, exist_ok=True)
        
        # [추가] 역순 생성: 다른 프로세스가 정순으로 생성 중인 종류를 뒤에서부터 도와 끝내기 위함
        # (seed가 output_idx로 결정되므로 어느 프로세스가 만들어도 결과는 동일, --skip_existing과 함께 사용)
        if getattr(args, "reverse_order", False):
            generation_plan = list(generation_plan)[::-1]
        # [추가] 샤딩: 생성 계획을 num_shards개로 나눠 shard_id번째만 처리 (여러 프로세스/GPU로 한 종류를 나눠 생성)
        # 계획과 seed가 output_idx로 결정되므로 샤드를 나눠도 결과는 한 프로세스로 생성한 것과 동일
        if getattr(args, "num_shards", 1) > 1:
            generation_plan = list(generation_plan)[args.shard_id::args.num_shards]

        for good_idx, mask_idx, output_idx in tqdm(generation_plan, desc=f"Generating {args.defect_type}"):
            good_path = os.path.join(good_dir, good_files[good_idx])
            mask_path = os.path.join(mask_dir, mask_files[mask_idx])
            
            print(f"\n[{output_idx+1}/{len(generation_plan)}] Processing: {good_files[good_idx]}")
            
            # 이어서 생성: 이미 결과가 있으면 건너뜀
            output_path = os.path.join(defect_output_dir, f"{output_idx:04d}_generated.png")
            if args.skip_existing and os.path.exists(output_path):
                continue
            
            # Use PIL and convert to numpy to ensure RGB format is consistent
            image_pil = Image.open(good_path).convert("RGB")
            mask_pil = Image.open(mask_path).convert("L")
            
            image_np = np.array(image_pil)
            mask_np = np.array(mask_pil)
            
            # [논문 반영] 정상 이미지와 마스크 전체를 512로 resize
            # 마스크와 정상 이미지 크기가 다르면 정상 이미지 크기에 맞춤
            if mask_np.shape[:2] != image_np.shape[:2]:
                mask_np = cv2.resize(mask_np, (image_np.shape[1], image_np.shape[0]), interpolation=cv2.INTER_NEAREST)
            interp = cv2.INTER_AREA if image_np.shape[0] > 512 else cv2.INTER_CUBIC
            crop_img_np = cv2.resize(image_np, (512, 512), interpolation=interp)
            crop_mask_np = cv2.resize(mask_np, (512, 512), interpolation=cv2.INTER_NEAREST)
            
            # Convert to Tensor
            
            # Image: [0, 255] -> [0.0, 1.0] -> Normalize to [-1.0, 1.0]
            # transforms.ToTensor() handles the HWC->CHW and /255 division automatically
            img_tensor = transforms.ToTensor()(crop_img_np)
            img_tensor = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])(img_tensor)
            img_tensor = img_tensor.unsqueeze(0).to(device, dtype=dtype)
            
            # Mask: [0, 255] -> [0.0, 1.0]
            mask_tensor = transforms.ToTensor()(crop_mask_np).unsqueeze(0).to(device, dtype=dtype)
            mask_tensor = (mask_tensor > 0.5).to(dtype)  # 이진 마스크 보장
            
            
            with torch.no_grad():
                defect_img, lpips_score = fixed_inference_batch(
                    model, img_tensor, mask_tensor, args.object_class,
                    num_samples=args.num_samples, steps=args.steps, guidance_scale=args.guidance_scale, batch_size=batch_size,
                    seed_offset=args.seed + output_idx * args.num_samples
                )
            
            # Save generated image
            output_name = f"{output_idx:04d}_generated.png"
            output_path = os.path.join(defect_output_dir, output_name)
            save_image((defect_img.float() + 1) / 2, output_path)
            
            # Save mask and original (512 resize된 버전)
            save_image(mask_tensor.float(), os.path.join(defect_output_dir, f"{output_idx:04d}_mask.png"))
            save_image((img_tensor.float() + 1) / 2, os.path.join(defect_output_dir, f"{output_idx:04d}_original.png"))
            
            inference_log["results"].append({
                "output_idx": output_idx, "input_image": good_path, "mask": mask_path, "lpips_score": lpips_score
            })
            
            if output_idx % 10 == 0: torch.cuda.empty_cache()

    # Save Log
    # [초안] log_path = os.path.join(args.output_dir, "inference_log.json")  → 결함 종류별로 덮어써짐
    log_name = f"inference_log_{args.defect_type}.json" if args.defect_type else "inference_log.json"
    log_path = os.path.join(args.output_dir, log_name)
    with open(log_path, "w") as f:
        json.dump(inference_log, f, indent=4)
    print(f"\nInference log saved to: {log_path}")

if __name__ == "__main__":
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
    
    # [논문 반영] 추가 인자
    parser.add_argument("--placeholder_token", type=str, default="sks", help="[V*] token (학습과 동일하게)")
    parser.add_argument("--seed", type=int, default=0, help="생성 seed 기준값")
    parser.add_argument("--skip_existing", action="store_true", help="이미 생성된 출력은 건너뜀 (이어서 생성)")
    parser.add_argument("--reverse_order", action="store_true", help="생성 계획을 역순으로 처리 (정순 프로세스와 같은 종류를 나눠 생성할 때)")
    parser.add_argument("--num_shards", type=int, default=1, help="생성 계획을 나눌 샤드 수")
    parser.add_argument("--shard_id", type=int, default=0, help="처리할 샤드 번호 (0 ~ num_shards-1)")

    args = parser.parse_args()

    inference(args)
