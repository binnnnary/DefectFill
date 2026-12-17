import argparse
import datetime
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data_loader import get_data_loaders
from model import BASE_MODEL_ID, DefectFillModel
from utils import save_checkpoint

NUM_RANDOM_BOXES = 30            # M_rand: 박스 30개
BOX_SIZE_RANGE = (0.03, 0.25)    # 한 변 길이 = 이미지 크기의 3% ~ 25%


def generate_seed_from_timestamp():
    """현재 시각(ms) 기반 seed"""
    return int(time.time() * 1000) % (2**31)


def now(fmt):
    return datetime.datetime.now().strftime(fmt)


def write_run_info(args, log_file):
    """학습 설정을 train_log.txt에 덧붙이고 train_config.json으로 저장"""
    defect = args.defect_type if args.defect_type else "all"
    bar = "=" * 60
    log_file.write(
        f"\n\n{bar}\n"
        f"Training started at {now('%Y-%m-%d %H:%M:%S')}\n"
        f"Object class: {args.object_class}\n"
        f"Defect type: {defect}\n"
        f"Config name: {args.config_name}\n"
        f"Lambda defect: {args.lambda_defect}\n"
        f"Lambda obj: {args.lambda_obj}\n"
        f"Lambda attn: {args.lambda_attn}\n"
        f"Alpha (obj branch bg weight): {args.alpha}\n"
        f"Random seed: {args.seed}\n"
        f"{bar}\n\n"
    )

    config = {"timestamp": now('%Y-%m-%dT%H:%M:%S'), "object_class": args.object_class, "defect_type": defect}
    for key in ["config_name", "lambda_defect", "lambda_obj", "lambda_attn", "alpha", "batch_size",
                "max_train_steps", "lora_rank", "lora_alpha", "text_encoder_lr", "unet_lr",
                "lr_warmup_steps", "save_steps", "seed", "lora_dropout", "placeholder_token"]:
        config[key] = getattr(args, key)
    config["data_split"] = "mvtec test/<type> sorted by filename, first N//3 for training"

    config_path = os.path.join(args.output_dir, "train_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
    print(f"Training config saved to: {config_path}")


def lora_params(module):
    return [p for n, p in module.named_parameters() if "lora" in n]


def apply_warmup(optimizer, base_lrs, step, warmup_steps):
    """처음 warmup_steps 동안 LR을 0 → 지정값으로 선형 증가"""
    if step >= warmup_steps:
        return
    scale = min(1.0, (step + 1) / warmup_steps)
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base_lr * scale


def encode(model, pixels):
    """VAE latent (scaling factor 적용, gradient 없음)"""
    with torch.no_grad():
        return model.pipeline.vae.encode(pixels).latent_dist.sample() * model.pipeline.vae.config.scaling_factor


def random_box_masks(images, num_boxes=NUM_RANDOM_BOXES, size_range=BOX_SIZE_RANGE):
    """M_rand: 이미지마다 크기가 랜덤인 사각형 num_boxes개를 채운 [B, 1, H, W] 마스크"""
    masks = torch.zeros_like(images[:, :1])
    h, w = masks.shape[-2:]
    lo, hi = int(min(h, w) * size_range[0]), int(min(h, w) * size_range[1])
    hi = max(lo + 1, hi)
    for canvas in masks[:, 0]:
        for _ in range(num_boxes):
            bh = torch.randint(lo, hi, (1,)).item()
            bw = torch.randint(lo, hi, (1,)).item()
            top = torch.randint(0, max(1, h - bh), (1,)).item()
            left = torch.randint(0, max(1, w - bw), (1,)).item()
            canvas[top:top + bh, left:left + bw] = 1.0
    return masks


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    tb_dir = os.path.join(args.output_dir, "tensorboard")
    for d in (args.output_dir, ckpt_dir, tb_dir):
        os.makedirs(d, exist_ok=True)

    log_file = open(os.path.join(args.output_dir, "train_log.txt"), "a")
    write_run_info(args, log_file)
    writer = SummaryWriter(tb_dir)

    loader = get_data_loaders(root_dir=args.data_dir, object_class=args.object_class,
                              batch_size=args.batch_size, defect_type=args.defect_type,
                              num_workers=args.num_workers)

    # [논문 반영] 학습은 float32 가중치로 (fp16 가중치를 AdamW로 직접 학습하면 수치가 불안정)
    weight_dtype = torch.float32
    model = DefectFillModel(device=device, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                            seed=args.seed, placeholder_token=args.placeholder_token,
                            lora_dropout=args.lora_dropout, torch_dtype=weight_dtype)
    pipe = model.pipeline

    base_lrs = [args.text_encoder_lr, args.unet_lr]
    optimizer = AdamW([
        {"params": lora_params(pipe.text_encoder), "lr": base_lrs[0]},
        {"params": lora_params(pipe.unet), "lr": base_lrs[1]},
    ])
    noise_scheduler = DDPMScheduler.from_pretrained(BASE_MODEL_ID, subfolder="scheduler")
    num_train_timesteps = noise_scheduler.config.num_train_timesteps

    pipe.unet.train()
    pipe.text_encoder.train()

    token = model.placeholder_token
    progress = tqdm(range(args.max_train_steps), desc="Training Progress")
    step = 0

    while step < args.max_train_steps:
        for batch in loader:
            if step >= args.max_train_steps:
                break

            images = batch["image"].to(device, dtype=weight_dtype)
            masks = batch["mask"].to(device, dtype=weight_dtype)
            objects = list(batch["object_class"])
            bsz = images.shape[0]

            apply_warmup(optimizer, base_lrs, step, args.lr_warmup_steps)
            model.attention_maps = {}

            # ---- Defect branch: P_def = "A photo of [V*]", 입력 마스크 = 결함 마스크 M ----
            def_embeds = model.get_text_embeddings([f"A photo of {token}"] * bsz, enable_grad=True)

            latents = encode(model, images)                      # z_0
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, num_train_timesteps, (bsz,), device=device)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)  # z_t

            if masks.dim() == 3:
                masks = masks.unsqueeze(1)
            latent_hw = latents.shape[-2:]
            defect_bg = encode(model, images * (1 - masks))     # b_def = E((1 - M) ⊙ I)
            defect_mask = F.interpolate(masks, size=latent_hw)

            # L_attn은 object branch에서 계산하므로 여기서는 attention map을 저장하지 않음
            def_out = model(noisy_latents=noisy_latents, masked_image_latents=defect_bg,
                            mask_latents=defect_mask, timesteps=timesteps,
                            encoder_hidden_states=def_embeds, compute_attention_loss=False)
            defect_loss = model.compute_defect_loss(def_out["noise_pred"], noise, defect_mask)

            # ---- Object branch: P_obj = "A [Object] with [V*]", 입력 마스크 = M_rand ----
            rand_masks = random_box_masks(images)
            # 객체 이름의 "_"는 공백으로 (metal_nut → "A metal nut with sks")
            obj_embeds = model.get_text_embeddings(
                [f"A {obj.replace('_', ' ')} with {token}" for obj in objects], enable_grad=True)

            # [논문 반영] L_obj는 L_def와 같은 ε, t, x_t를 공유
            rand_bg = encode(model, images * (1 - rand_masks))   # b_rand = E((1 - M_rand) ⊙ I)
            rand_mask = F.interpolate(rand_masks, size=latent_hw)
            obj_out = model(noisy_latents=noisy_latents, masked_image_latents=rand_bg,
                            mask_latents=rand_mask, timesteps=timesteps,
                            encoder_hidden_states=obj_embeds, compute_attention_loss=True,
                            attention_target_mask=defect_mask)  # [논문 반영] L_attn 목표는 결함 마스크 M (Eq. 8)

            attention_loss = obj_out["attention_loss"]
            # [논문 반영] Eq.(7): M' = M + α(1 - M), M은 결함 마스크
            object_loss = model.compute_object_loss(obj_out["noise_pred"], noise, defect_mask, alpha=args.alpha)

            total_loss = args.lambda_defect * defect_loss + args.lambda_obj * object_loss + args.lambda_attn * attention_loss

            if torch.isnan(total_loss):
                print(f"Warning: NaN loss detected at step {step}")
                log_file.write(f"Warning: NaN loss at step {step}\n")
                optimizer.zero_grad()
                continue

            total_loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            progress.update(1)
            step += 1

            for tag, value in [("Defect", defect_loss), ("Object", object_loss),
                               ("Attention", attention_loss), ("Total", total_loss)]:
                writer.add_scalar(f"Loss/{tag}", value.item(), step)
            if step % 10 == 0:
                for i, group in enumerate(optimizer.param_groups):
                    writer.add_scalar(f"LearningRate/group{i}", group["lr"], step)

            if step % args.save_steps == 0 or step == args.max_train_steps:
                save_checkpoint(model, optimizer, step, os.path.join(ckpt_dir, f"checkpoint_{step}.pt"))
                log_file.write(f"Checkpoint saved at step {step}\n")

    final_path = os.path.join(ckpt_dir, "checkpoint_final.pt")
    save_checkpoint(model, optimizer, step, final_path)
    print(f"Final model saved to: {final_path}")

    writer.close()
    log_file.close()
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train DefectFill model")

    # 경로
    parser.add_argument("--data_dir", type=str, required=True, help="MVTec AD 원본 루트 (<root>/<obj>/test, ground_truth, train/good)")
    parser.add_argument("--object_class", type=str, required=True, help="Object class to train on")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save models")

    # loss 가중치 (논문: 0.5 / 0.2 / 0.05, α = 0.3)
    parser.add_argument("--lambda_defect", type=float, default=0.5, help="Defect loss weight (L_def)")
    parser.add_argument("--lambda_obj", type=float, default=0.2, help="Object integrity loss weight (L_obj)")
    parser.add_argument("--lambda_attn", type=float, default=0.05, help="Attention loss weight (L_attn)")
    parser.add_argument("--alpha", type=float, default=0.3, help="Background weight for object branch")

    # 학습 설정
    parser.add_argument("--config_name", type=str, default="base", help="Experiment name (base/tex/obj)")
    parser.add_argument("--defect_type", type=str, default=None, help="Specific defect type to train on")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--text_encoder_lr", type=float, default=4e-5)
    parser.add_argument("--unet_lr", type=float, default=2e-4)
    parser.add_argument("--max_train_steps", type=int, default=2000)
    parser.add_argument("--lr_warmup_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=-1, help="-1 for timestamp-based seed")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout (paper: 0.1)")
    parser.add_argument("--placeholder_token", type=str, default="sks", help="[V*] token (paper: 'sks')")
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.seed == -1:
        args.seed = generate_seed_from_timestamp()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train(args)
