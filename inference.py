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
from utils import load_checkpoint, compute_spatial_lpips, compute_spatial_lpips_batch
from torchvision.utils import save_image
from torchvision import transforms


def smart_crop_dynamic(image, mask, base_size=512):
    """
    Crops the image to fit the defect. 
    - If defect < 512: Crops 512x512 (No Resize).
    - If defect > 512: Crops square enclosing defect, then resizes to 512.
    """
    h, w = image.shape[:2]
    
    # Find the Bounding Box of the defect
    y_indices, x_indices = np.where(mask > 0)
    
    if len(y_indices) == 0:
        # No defect? Return center crop 512
        cy, cx = h // 2, w // 2
        crop_size = base_size
    else:
        min_y, max_y = np.min(y_indices), np.max(y_indices)
        min_x, max_x = np.min(x_indices), np.max(x_indices)
        
        defect_h = max_y - min_y
        defect_w = max_x - min_x
        
        # Center of the defect
        cy = min_y + defect_h // 2
        cx = min_x + defect_w // 2
        
        # Determine the Crop Size
        # We need a box big enough to hold the defect + some context padding
        # But at minimum, it must be 512.
        max_dim = max(defect_h, defect_w)
        padding = 50 # Add 50px context around edges if possible
        
        crop_size = max(base_size, max_dim + padding)
    
    # Calculate Crop Coordinates (Square Box)
    half_size = crop_size // 2
    x1 = cx - half_size
    y1 = cy - half_size
    x2 = x1 + crop_size
    y2 = y1 + crop_size
    
    # Handle Edge Cases (Shift box if it goes out of bounds)
    if x1 < 0: x2 -= x1; x1 = 0
    if y1 < 0: y2 -= y1; y1 = 0
    if x2 > w: x1 -= (x2 - w); x2 = w
    if y2 > h: y1 -= (y2 - h); y2 = h
    
    # Double check we didn't shrink below image dims (e.g. if image is smaller than crop_size)
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w, x2); y2 = min(h, y2)

    # Perform the Crop
    crop_img = image[y1:y2, x1:x2]
    crop_mask = mask[y1:y2, x1:x2]
    
    # Resize ONLY if the crop is larger than 512
    # (If crop_size was 512, this does nothing. If it was 570, it shrinks slightly.)
    if crop_img.shape[0] != base_size or crop_img.shape[1] != base_size:
        crop_img = cv2.resize(crop_img, (base_size, base_size), interpolation=cv2.INTER_AREA)
        # Use NEAREST for mask to keep edges sharp
        crop_mask = cv2.resize(crop_mask, (base_size, base_size), interpolation=cv2.INTER_NEAREST)
        
    return crop_img, crop_mask


def get_generation_mask_files(mask_dir, img_dir, mask_split="heldout", train_ratio=1/3, split_seed=0):
    """
    [논문 반영] 생성에 사용할 마스크 파일 목록.
    - "heldout": 학습에 쓰지 않은 나머지 2/3 결함의 마스크 (논문 Sec. 4)
    - "train":   학습에 쓴 1/3 결함의 마스크
    - "all":     mask_dir의 모든 마스크 (초안 동작)
    split은 data_loader.split_defect_files와 같은 train_ratio/seed를 써야 학습 split과 일치합니다.
    """
    from data_loader import split_defect_files, find_mask_path, IMAGE_EXTS
    all_masks = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])
    if mask_split == "all" or img_dir is None or not os.path.exists(img_dir):
        return all_masks

    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(IMAGE_EXTS)])
    train_files, heldout_files = split_defect_files(img_files, train_ratio, split_seed)
    selected = heldout_files if mask_split == "heldout" else train_files
    mask_files = []
    for f in selected:
        p = find_mask_path(mask_dir, f)
        if p is not None:
            mask_files.append(os.path.basename(p))
    return sorted(mask_files)


def get_flux_mvtec7_resources(data_dir, object_class, defect_type, mask_split="heldout"):
    """
    layout="flux_mvtec7" 용 생성 자원.
      정상 이미지: <obj>/train/good
      마스크:      <obj>/ground_truth/<type>/*_mask.png (전체)
      학습 이미지: <obj>/train/<type> (이미 1/3 split됨)
    mask_split:
      "heldout" - 학습 이미지에 대응하지 않는 마스크 (= 나머지 2/3, 논문 Sec. 4)
      "train"   - 학습 이미지에 대응하는 마스크
      "all"     - 전체 마스크
    """
    from data_loader import find_mask_path, IMAGE_EXTS
    good_dir = os.path.join(data_dir, object_class, "train", "good")
    mask_dir = os.path.join(data_dir, object_class, "ground_truth", defect_type)
    img_dir = os.path.join(data_dir, object_class, "train", defect_type)

    num_good_images = len([f for f in os.listdir(good_dir) if f.endswith(IMAGE_EXTS)]) if os.path.exists(good_dir) else 0
    if not os.path.exists(mask_dir):
        return num_good_images, 0, good_dir, None, []

    all_masks = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])
    train_imgs = sorted([f for f in os.listdir(img_dir) if f.endswith(IMAGE_EXTS)]) if os.path.exists(img_dir) else []
    train_masks = set()
    for f in train_imgs:
        p = find_mask_path(mask_dir, f)
        if p is not None:
            train_masks.add(os.path.basename(p))

    if mask_split == "heldout":
        mask_files = [m for m in all_masks if m not in train_masks]
    elif mask_split == "train":
        mask_files = [m for m in all_masks if m in train_masks]
    else:
        mask_files = all_masks
    print(f"[flux_mvtec7] {object_class}/{defect_type}: masks total={len(all_masks)}, "
          f"train={len(train_masks)}, selected({mask_split})={len(mask_files)}, good={num_good_images}")
    return num_good_images, len(mask_files), good_dir, mask_dir, mask_files


def count_available_resources(data_dir, object_class, defect_type, mask_split="all", train_ratio=1/3, split_seed=0,
                              layout="default"):
    """Counts available good images and reference masks for synthetic generation.

    [논문 반영] mask_split 인자 추가 (기본값 "all"은 초안 동작과 동일). 반환값에 mask_files 추가.
    layout="flux_mvtec7"이면 get_flux_mvtec7_resources 사용.
    """
    if layout == "flux_mvtec7":
        return get_flux_mvtec7_resources(data_dir, object_class, defect_type, mask_split)

    # Good images directory
    good_dir = os.path.join(data_dir, object_class, "test", "good")
    num_good_images = len([f for f in os.listdir(good_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]) if os.path.exists(good_dir) else 0
    
    # Mask directory (prioritize training masks for reference)
    train_mask_dir = os.path.join(data_dir, object_class, "train", "defective_masks", defect_type)
    test_mask_dir = os.path.join(data_dir, object_class, "test", "defective_masks", defect_type)
    
    if os.path.exists(train_mask_dir):
        num_masks = len([f for f in os.listdir(train_mask_dir) if f.endswith('.png')])
        mask_dir = train_mask_dir
    elif os.path.exists(test_mask_dir):
        num_masks = len([f for f in os.listdir(test_mask_dir) if f.endswith('.png')])
        mask_dir = test_mask_dir
    else:
        num_masks = 0
        mask_dir = None

    # [논문 반영] held-out split 적용
    mask_files = []
    if mask_dir is not None:
        img_dir = os.path.join(os.path.dirname(os.path.dirname(mask_dir)), "defective", defect_type)
        mask_files = get_generation_mask_files(mask_dir, img_dir, mask_split, train_ratio, split_seed)
        num_masks = len(mask_files)

    return num_good_images, num_masks, good_dir, mask_dir, mask_files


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
        use_new_token=args.use_new_token,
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
    
    # ========== torch.compile Optimization (Optional) ==========
    if hasattr(torch, 'compile') and args.use_compile:
        print("Compiling UNet with torch.compile (this may take 5-15 minutes for max-autotune)...")
        print("Note: First run triggers compilation. Subsequent runs will be significantly faster.")
        
        # Compiler settings
        torch._inductor.config.conv_1x1_as_mm = True
        torch._inductor.config.coordinate_descent_tuning = True
        torch._inductor.config.epilogue_fusion = False
        torch._inductor.config.coordinate_descent_check_all_directions = True
        
        try:
            # Compile UNet (the main computational bottleneck)
            model.pipeline.unet = torch.compile(
                model.pipeline.unet,
                mode="max-autotune",   # Aggressive auto-tuning
                fullgraph=True,        # Full graph compilation
                dynamic=False          # Fixed input size (512x512) for best speed
            )
            
            # Compile VAE decoder
            model.pipeline.vae.decode = torch.compile(
                model.pipeline.vae.decode,
                mode="max-autotune",
                dynamic=False
            )
            print("Compilation configuration complete!")
            
        except Exception as e:
            print(f"Warning: fullgraph compilation failed ({e}), falling back to reduce-overhead mode...")
            model.pipeline.unet = torch.compile(
                model.pipeline.unet,
                mode="reduce-overhead",
                fullgraph=False,
                dynamic=False
            )
            print("Fallback compilation complete!")
        
        # ========== Warmup: Trigger JIT Compilation ==========
        print("Warming up compiled model...")
        dummy_img = torch.randn(1, 3, 512, 512, device=device, dtype=dtype)
        dummy_mask = torch.randn(1, 1, 512, 512, device=device, dtype=dtype)
        dummy_mask = (dummy_mask > 0).float()  # Binarize mask
        dummy_img = dummy_img * 2 - 1          # Map to [-1, 1]
        
        with torch.no_grad():
            try:
                warmup_prompt = f"A {args.object_class} with {model.placeholder_token}"
                _ = model.generate(
                    image=dummy_img,
                    mask=dummy_mask,
                    prompt=warmup_prompt,
                    num_inference_steps=1,  # 1 step is enough to trigger JIT
                    guidance_scale=7.5,
                )
            except Exception as warmup_error:
                print(f"Warmup warning (non-critical): {warmup_error}")
        
        del dummy_img, dummy_mask
        torch.cuda.empty_cache()
        print("Warmup complete! Model is optimized.")

    def fixed_inference_batch(model, clean_image, mask, object_class, defect_type, 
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

    # Transformations
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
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
            args.data_dir, args.object_class, args.defect_type,
            mask_split=args.mask_split, train_ratio=args.train_ratio, split_seed=args.split_seed,
            layout=args.data_layout
        )
        print(f"Masks for generation (mask_split={args.mask_split}): {num_masks}")
        
        if num_good == 0 or num_masks == 0:
            print("Error: Missing images or masks.")
            return
            
        generation_plan = calculate_generation_plan(num_good, num_masks, args.total_images)
        good_files = sorted([f for f in os.listdir(good_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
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
            
            # --- SMART CROP LOGIC START ---
            
            # Load Images as Numpy Arrays (for Smart Crop)
            # Use PIL and convert to numpy to ensure RGB format is consistent
            image_pil = Image.open(good_path).convert("RGB")
            mask_pil = Image.open(mask_path).convert("L")
            
            image_np = np.array(image_pil)
            mask_np = np.array(mask_pil)
            
            # --- DILATION LOGIC (Must match training) ---
            if args.dilate_mask:
                # Ensure kernel size is odd
                k_size = args.mask_kernel_size if args.mask_kernel_size % 2 == 1 else args.mask_kernel_size + 1
                kernel = np.ones((k_size, k_size), np.uint8)
                
                # Apply dilation
                # Note: mask_np is usually 0-255. cv2.dilate works fine on uint8.
                mask_np = cv2.dilate(mask_np, kernel, iterations=1)
                
                print(f"Dilated mask with kernel {k_size}")
            # --------------------------------------------------

            # Apply Smart Crop
            # This returns a 512x512 patch focused on the defect area
            # (No resizing blur unless defect > 512px)
            if args.smart_crop:
                # [초안] 결함 주변 512 patch crop (논문에 없는 기능)
                crop_img_np, crop_mask_np = smart_crop_dynamic(image_np, mask_np, base_size=512)
            else:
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
                    model, img_tensor, mask_tensor, args.object_class, args.defect_type, 
                    num_samples=args.num_samples, steps=args.steps, guidance_scale=args.guidance_scale, batch_size=batch_size,
                    seed_offset=args.seed + output_idx * args.num_samples
                )
            
            # Save generated image
            output_name = f"{output_idx:04d}_generated.png"
            output_path = os.path.join(defect_output_dir, output_name)
            save_image((defect_img.float() + 1) / 2, output_path)
            
            # Save mask and original (These will now be the CROPPED versions, which is correct)
            save_image(mask_tensor.float(), os.path.join(defect_output_dir, f"{output_idx:04d}_mask.png"))
            save_image((img_tensor.float() + 1) / 2, os.path.join(defect_output_dir, f"{output_idx:04d}_original.png"))
            
            inference_log["results"].append({
                "output_idx": output_idx, "input_image": good_path, "mask": mask_path, "lpips_score": lpips_score
            })
            
            if output_idx % 10 == 0: torch.cuda.empty_cache()

    # Mode B: Process Existing Directories/Files (Traditional Inference)
    elif getattr(args, "image_dir", None) or args.image_path:
        # Implementation similar to above but iterates through provided paths
        pass 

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
    parser.add_argument("--image_path", type=str, help="Single image path")
    parser.add_argument("--num_samples", type=int, default=8, help="Samples per image (for LPIPS selection)")
    parser.add_argument("--steps", type=int, default=50, help="Diffusion steps")
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--total_images", type=int, default=100, help="Total synthetic images to create")
    parser.add_argument("--batch_size", type=int, default=4, help="Parallel generation batch size")
    parser.add_argument("--use_compile", action="store_true", help="Enable torch.compile (PyTorch 2.0+)")
    parser.add_argument("--lora_rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--dilate_mask", type=str, default="False", help="Whether to dilate masks (True/False)")
    parser.add_argument("--mask_kernel_size", type=int, default=3, help="Size of dilation kernel")
    
    # [논문 반영] 추가 인자
    parser.add_argument("--placeholder_token", type=str, default="sks", help="[V*] token (학습과 동일하게)")
    parser.add_argument("--use_new_token", action="store_true", help="초안 방식 새 토큰 사용 시 (학습과 동일하게)")
    parser.add_argument("--mask_split", type=str, default="heldout", choices=["heldout", "train", "all"],
                        help="생성에 쓸 마스크: heldout(논문, 학습에 안 쓴 2/3), train, all(초안)")
    parser.add_argument("--train_ratio", type=float, default=1/3, help="학습 시 사용한 train_ratio")
    parser.add_argument("--split_seed", type=int, default=0, help="학습 시 사용한 split_seed")
    parser.add_argument("--data_layout", type=str, default="default", choices=["default", "flux_mvtec7"])
    parser.add_argument("--seed", type=int, default=0, help="생성 seed 기준값")
    parser.add_argument("--skip_existing", action="store_true", help="이미 생성된 출력은 건너뜀 (이어서 생성)")
    parser.add_argument("--reverse_order", action="store_true", help="생성 계획을 역순으로 처리 (정순 프로세스와 같은 종류를 나눠 생성할 때)")
    parser.add_argument("--num_shards", type=int, default=1, help="생성 계획을 나눌 샤드 수")
    parser.add_argument("--shard_id", type=int, default=0, help="처리할 샤드 번호 (0 ~ num_shards-1)")
    parser.add_argument("--smart_crop", action="store_true", help="초안 방식 smart crop 사용 (기본: 전체 512 resize)")

    args = parser.parse_args()
    args.dilate_mask = args.dilate_mask.lower() == "true" # Handle boolean conversion

    inference(args)
