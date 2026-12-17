import os

import torch
import torch.nn.functional as F


def _lora_only(module):
    """state_dict에서 LoRA 가중치만 골라 반환"""
    return {name: tensor for name, tensor in module.state_dict().items() if "lora" in name}


def _restore_lora(module, lora_state):
    """저장된 LoRA 가중치를 module의 state_dict에 덮어쓴 뒤 다시 로드 (없는 key는 무시)"""
    state = module.state_dict()
    for name, tensor in lora_state.items():
        if name in state:
            state[name] = tensor.to(state[name].device)
    module.load_state_dict(state)


def save_checkpoint(model, optimizer, step, path):
    """text encoder / UNet의 LoRA 가중치와 optimizer 상태를 저장"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pipe = model.pipeline
    torch.save({
        "step": step,
        "text_encoder_lora": _lora_only(pipe.text_encoder),
        "unet_lora": _lora_only(pipe.unet),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
    }, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model, optimizer, path) -> int:
    """LoRA 가중치(와 optimizer 상태)를 불러오고 저장된 step을 반환. 파일이 없으면 0."""
    if not os.path.exists(path):
        print(f"Checkpoint {path} not found, starting from scratch")
        return 0

    # VRAM 사용량이 튀지 않도록 CPU로 먼저 로드
    ckpt = torch.load(path, map_location="cpu")
    _restore_lora(model.pipeline.text_encoder, ckpt["text_encoder_lora"])
    _restore_lora(model.pipeline.unet, ckpt["unet_lora"])

    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    print(f"Checkpoint loaded from {path}")
    return ckpt["step"]


def compute_spatial_lpips_batch(lpips_model, reference, samples, mask, smooth_boundary=True):
    """
    마스크 영역 안의 spatial LPIPS를 샘플 N개에 대해 한 번에 계산 (Low-Fidelity Selection용).

    reference를 N개로 복제해 LPIPS의 paired batch 모드로 한 번의 forward에 처리합니다.

    Args:
        lpips_model: spatial=True로 만든 LPIPS 모델
        reference: 기준 이미지 [1, 3, H, W], 범위 [-1, 1]
        samples: 생성 샘플 [N, 3, H, W], 범위 [-1, 1]
        mask: 결함 마스크 [1, 1, H, W], 범위 [0, 1]
        smooth_boundary: 마스크 경계를 5x5 평균 필터로 부드럽게 할지 여부

    Returns:
        [N] 크기의 마스크 가중 평균 LPIPS
    """
    n = samples.shape[0]
    lpips_dtype = next(lpips_model.parameters()).dtype  # LPIPS는 자기 파라미터 dtype(FP32)으로 계산

    dist_map = lpips_model(reference.repeat(n, 1, 1, 1).to(dtype=lpips_dtype),
                           samples.to(dtype=lpips_dtype))  # [N, 1, h, w]

    # 마스크를 LPIPS 거리 맵 해상도로 맞춤
    weight = F.interpolate(mask.repeat(n, 1, 1, 1).to(dtype=dist_map.dtype),
                           size=dist_map.shape[-2:], mode="bilinear", align_corners=False)
    if smooth_boundary:
        weight = F.avg_pool2d(F.pad(weight, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)

    numerator = (dist_map * weight).sum(dim=(2, 3))     # [N, 1]
    denominator = weight.sum(dim=(2, 3)) + 1e-8         # [N, 1]
    return (numerator / denominator).squeeze(1)
