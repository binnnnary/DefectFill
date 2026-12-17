import math
from typing import Dict, Optional

import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
from diffusers.models.attention_processor import Attention, AttnProcessor
from peft import LoraConfig, get_peft_model

BASE_MODEL_ID = "sd2-community/stable-diffusion-2-inpainting"
UNET_LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
TEXT_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]


class AttentionStoreProcessor(AttnProcessor):
    """일반 attention 계산을 그대로 하면서, UNet decoder cross-attention의 확률 맵을 model.attention_maps에 저장"""

    def __init__(self, model=None, name=None):
        super().__init__()
        self.model = model
        # 등록 시점의 모듈 이름 (매 호출마다 named_modules()를 돌지 않도록 저장)
        self.name = name
        self.records_map = name is not None and "attn2" in name and "up_blocks" in name

    def _should_store(self, is_cross_attention):
        if not (is_cross_attention and self.records_map and self.model is not None):
            return False
        return getattr(self.model, "store_attention", True)  # 생성 단계에서는 저장하지 않음

    def __call__(self, attn: Attention, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        # temb는 diffusers processor 인터페이스상 keyword로 들어올 수 있어 받아두기만 함
        batch_size, query_len, _ = hidden_states.shape
        attention_mask = attn.prepare_attention_mask(attention_mask, query_len, batch_size)

        is_cross = encoder_hidden_states is not None
        context = encoder_hidden_states if is_cross else hidden_states

        q = attn.head_to_batch_dim(attn.to_q(hidden_states))
        k = attn.head_to_batch_dim(attn.to_k(context))
        v = attn.head_to_batch_dim(attn.to_v(context))

        probs = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * attn.scale, dim=-1)

        if self._should_store(is_cross):
            self._store(probs, batch_size, attn.heads, query_len, context.shape[1])

        out = attn.batch_to_head_dim(torch.matmul(probs, v))
        out = attn.to_out[0](out)
        return attn.to_out[1](out)

    def _store(self, probs, batch_size, heads, query_len, key_len):
        expected = batch_size * heads * query_len * key_len
        if probs.numel() != expected:
            print(f"Warning: Attention shape mismatch - Elements: {probs.numel()}, Expected: {expected}")
            return
        if not hasattr(self.model, "attention_maps"):
            self.model.attention_maps = {}
        # [논문 반영] L_attn의 gradient가 흘러야 하므로 detach 하지 않음
        self.model.attention_maps[self.name] = probs.reshape(batch_size, heads, query_len, key_len)


def _lora_config(rank, alpha, dropout, targets):
    return LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                      target_modules=targets, init_lora_weights="gaussian")


class DefectFillModel(nn.Module):
    def __init__(self, device="cuda", lora_rank=8, lora_alpha=16, seed=42, placeholder_token="sks",
                 lora_dropout=0.1, torch_dtype=torch.float16):
        """
        SD2 inpainting + LoRA(text encoder, UNet attention projection).

        [논문 반영]
        - placeholder_token: [V*]로 기존 희귀 단어 "sks"를 사용 (토큰 추가 없음)
        - LoRA rank 8 / alpha 16 / dropout 0.1, attention projection 행렬만 학습 (Appendix A)
        - torch_dtype: 학습은 float32 권장, 생성은 float16 가능
        """
        super().__init__()
        torch.manual_seed(seed)
        self.torch_dtype = torch_dtype
        self.store_attention = True

        self.pipeline = StableDiffusionInpaintPipeline.from_pretrained(
            BASE_MODEL_ID, torch_dtype=torch_dtype).to(device)
        self.scheduler = DDIMScheduler.from_pretrained(BASE_MODEL_ID, subfolder="scheduler")
        self.pipeline.set_progress_bar_config(disable=True)
        self.scheduler.set_timesteps(30)

        self.placeholder_token = placeholder_token
        self.placeholder_token_id = self._single_token_id(placeholder_token)
        print(f"[V*] Using existing token '{placeholder_token}' (id={self.placeholder_token_id})")

        # LoRA 적용 순서(UNet → text encoder)는 gaussian 초기화의 난수 순서와 연결되므로 유지
        self.pipeline.unet = get_peft_model(
            self.pipeline.unet, _lora_config(lora_rank, lora_alpha, lora_dropout, UNET_LORA_TARGETS))
        self.pipeline.text_encoder = get_peft_model(
            self.pipeline.text_encoder, _lora_config(lora_rank, lora_alpha, lora_dropout, TEXT_LORA_TARGETS))
        self.pipeline.vae.requires_grad_(False)

        # Low-Fidelity Selection용 spatial LPIPS (VGG)
        self.lpips_model = lpips.LPIPS(net='vgg', spatial=True).to(device)

        self.attention_maps = {}
        self.register_attention_processor()
        self.defect_token_indices = []

    def _single_token_id(self, word):
        ids = self.pipeline.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"[V*] 토큰 '{word}'이 {len(ids)}개 토큰으로 분리됩니다. "
                f"단일 토큰 단어를 사용하세요 (논문: 'sks').")
        return ids[0]

    def register_attention_processor(self):
        """UNet의 모든 cross-attention(attn2)에 AttentionStoreProcessor를 연결"""
        self.attention_maps = {}
        for name, module in self.pipeline.unet.named_modules():
            if isinstance(module, Attention) and "attn2" in name:
                module.processor = AttentionStoreProcessor(model=self, name=name)

    @staticmethod
    def _token_attention(attn_map, b, token_idx, size):
        """[B, heads, HW, 77] map에서 b번째 샘플의 token_idx 열을 head 평균 → size로 bilinear resize. 정사각형이 아니면 None"""
        per_pixel = attn_map[b, :, :, token_idx].mean(dim=0)
        side = int(math.sqrt(per_pixel.shape[0]))
        if side * side != per_pixel.shape[0]:
            return None
        grid = per_pixel.reshape(side, side)[None, None]
        return F.interpolate(grid, size=size, mode='bilinear', align_corners=False).squeeze()

    def get_attention_loss(self, mask_latents: torch.Tensor) -> torch.Tensor:
        """L_attn = ||A_t^[V*] - M||^2 : decoder cross-attention map의 [V*] 토큰 평균과 결함 마스크의 MSE"""
        device = mask_latents.device
        decoder_maps = [m for name, m in self.attention_maps.items() if "up_blocks" in name]
        if not decoder_maps:
            return torch.tensor(0.0, device=device)

        if mask_latents.dim() == 3:
            mask_latents = mask_latents.unsqueeze(1)
        n = mask_latents.shape[0]
        loss = torch.tensor(0.0, device=device)

        for b in range(n):
            token_idx = self.defect_token_indices[b] if b < len(self.defect_token_indices) else -1
            if token_idx < 0:
                continue
            target = mask_latents[b].squeeze(0)  # (h, w)
            maps = [self._token_attention(m, b, token_idx, target.shape)
                    for m in decoder_maps if b < m.shape[0]]
            maps = [m for m in maps if m is not None]
            if maps:
                loss += F.mse_loss(torch.stack(maps).mean(dim=0), target)

        return loss / n if n > 0 else loss

    def get_text_embeddings(self, prompts, enable_grad=True):
        """프롬프트를 인코딩하고, 각 프롬프트에서 [V*] 토큰 위치를 self.defect_token_indices에 기록"""
        if isinstance(prompts, str):
            prompts = [prompts]
        tok = self.pipeline.tokenizer
        input_ids = tok(prompts, padding="max_length", max_length=tok.model_max_length,
                        truncation=True, return_tensors="pt").to(self.pipeline.device).input_ids

        self.defect_token_indices = []
        for ids in input_ids:
            hits = (ids == self.placeholder_token_id).nonzero(as_tuple=True)[0]
            self.defect_token_indices.append(hits[0].item() if len(hits) > 0 else -1)

        with torch.set_grad_enabled(enable_grad and torch.is_grad_enabled()):
            return self.pipeline.text_encoder(input_ids)[0]

    def forward(
        self,
        noisy_latents: torch.Tensor,
        masked_image_latents: torch.Tensor,
        mask_latents: torch.Tensor,
        timesteps: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        compute_attention_loss: bool = True,
        attention_target_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        학습용 forward. UNet 입력은 [x_t(4), b(4), M(1)] 9채널.

        compute_attention_loss: L_attn은 object branch(P_obj)에서만 계산 (Sec. 3.2)
        attention_target_mask: L_attn 목표 마스크(결함 마스크 M). None이면 mask_latents 사용
        """
        self.attention_maps = {}
        self.store_attention = compute_attention_loss
        unet_input = torch.cat([noisy_latents, masked_image_latents, mask_latents], dim=1)
        noise_pred = self.pipeline.unet(unet_input, timesteps, encoder_hidden_states=encoder_hidden_states).sample

        if compute_attention_loss:
            target = mask_latents if attention_target_mask is None else attention_target_mask
            attention_loss = self.get_attention_loss(target)
        else:
            attention_loss = torch.tensor(0.0, device=noise_pred.device)

        self.attention_maps = {}  # 계산 그래프 참조 해제
        self.store_attention = True
        return {"noise_pred": noise_pred, "attention_loss": attention_loss}

    @staticmethod
    def compute_masked_mse(noise_pred: torch.Tensor, noise: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """마스크 가중 MSE: sum(mask * (pred - eps)^2) / sum(mask)"""
        return torch.sum(mask * ((noise_pred - noise) ** 2)) / (torch.sum(mask) + 1e-8)

    def compute_defect_loss(self, noise_pred, noise, mask_latents):
        """L_def: 결함 마스크 M 영역의 MSE (Eq. 6)"""
        return self.compute_masked_mse(noise_pred, noise, mask_latents)

    def compute_object_loss(self, noise_pred, noise, mask_latents, alpha: float = 0.3):
        """L_obj: M' = M + alpha * (1 - M) 가중 MSE (Eq. 7). mask_latents는 결함 마스크 M"""
        return self.compute_masked_mse(noise_pred, noise, mask_latents + alpha * (1 - mask_latents))

    def _encode(self, pixels):
        return self.pipeline.vae.encode(pixels).latent_dist.sample() * self.pipeline.vae.config.scaling_factor

    def generate(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        prompt: str,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        마스크 영역에 결함을 생성 (Sec. 3.3). 9채널 입력 + CFG.
        매 step 후 마스크 바깥은 같은 시점으로 diffuse한 정상 이미지 latent로 교체해 배경을 보존.
        반환 범위는 [0, 1].
        """
        device, dtype = image.device, image.dtype
        bsz = image.shape[0]
        self.store_attention = False

        if image.min() >= 0 and image.max() <= 1:
            image = 2 * image - 1
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        if mask.max() > 1:
            mask = mask / 255.0

        with torch.no_grad():
            clean_latents = self._encode(image)
            background_latents = self._encode(image * (1 - mask))
        mask_latents = F.interpolate(mask, size=clean_latents.shape[-2:], mode='nearest')

        # CFG: [uncond(""), cond] 순서
        cond = self.get_text_embeddings([prompt] * bsz, enable_grad=False)
        uncond = self.get_text_embeddings([""] * bsz, enable_grad=False)
        prompt_embeds = torch.cat([uncond, cond])
        static_input = torch.cat([background_latents.repeat(2, 1, 1, 1), mask_latents.repeat(2, 1, 1, 1)], dim=1)

        self.scheduler.set_timesteps(num_inference_steps)
        timesteps = self.scheduler.timesteps
        latents = torch.randn(clean_latents.shape, generator=generator, device=device, dtype=dtype)

        for i, t in enumerate(timesteps):
            unet_input = torch.cat([latents.repeat(2, 1, 1, 1), static_input], dim=1)
            t_batch = torch.full((bsz * 2,), int(t), device=device, dtype=torch.long)
            pred_uncond, pred_cond = self.pipeline.unet(
                unet_input, t_batch, encoder_hidden_states=prompt_embeds).sample.chunk(2)
            noise_pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

            # [논문 반영] Eq.(1): step 결과와 같은 시점(다음 timestep)으로 정상 이미지를 diffuse.
            # 마지막 step 뒤에는 noise 없는 원본 latent로 배경을 채움
            if i + 1 < len(timesteps):
                bg_noise = torch.randn(clean_latents.shape, generator=generator, device=device, dtype=dtype)
                known = self.scheduler.add_noise(clean_latents, bg_noise, timesteps[i + 1])
            else:
                known = clean_latents
            latents = mask_latents * latents + (1 - mask_latents) * known

        with torch.no_grad():
            images = self.pipeline.vae.decode(latents / self.pipeline.vae.config.scaling_factor).sample

        self.store_attention = True
        return (images + 1) / 2
