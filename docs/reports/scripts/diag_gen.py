"""생성이 noisy한 원인 진단: 같은 (이미지, 마스크, seed)로 조건만 바꿔 생성해 비교."""
import sys, os
sys.path.insert(0, os.path.expanduser("~/DefectFill"))
import torch, numpy as np
from PIL import Image
from model import DefectFillModel
from utils import load_checkpoint

OUT = sys.argv[1]
obj, dtype_name = "hazelnut", sys.argv[2]
dtype = torch.float16 if dtype_name == "fp16" else torch.float32
ckpt = os.path.expanduser(f"~/DefectFill/outputs/flux_mvtec7/{obj}/crack/checkpoints/checkpoint_final.pt")
gen_dir = os.path.expanduser(f"~/DefectFill/outputs/generated/flux_mvtec7/{obj}/crack")

def load(p, mode):
    im = Image.open(p).convert(mode).resize((512, 512))
    a = torch.from_numpy(np.array(im)).float() / 255.0
    return a.permute(2, 0, 1) if a.ndim == 3 else a[None]

img = load(f"{gen_dir}/0003_original.png", "RGB")[None].cuda().to(dtype)
mask = (load(f"{gen_dir}/0003_mask.png", "L")[None] > 0.5).float().cuda().to(dtype)

model = DefectFillModel(device="cuda", torch_dtype=dtype)
# 로딩 전후 비교로 실제 반영 여부 확인
before = {k: v.clone() for k, v in model.pipeline.unet.state_dict().items() if "lora_B" in k}
load_checkpoint(model, None, ckpt)
after = {k: v for k, v in model.pipeline.unet.state_dict().items() if "lora_B" in k}
changed = sum(not torch.equal(before[k], after[k]) for k in before)
print(f"[{dtype_name}] unet lora_B changed by load: {changed}/{len(before)}")
model.pipeline.unet.eval(); model.pipeline.text_encoder.eval()

prompt = "A hazelnut with sks"
results = []
def run(tag, gs, lora=True):
    g = torch.Generator(device="cuda").manual_seed(0)
    ctx = model.pipeline.unet.disable_adapter() if not lora else torch.no_grad()
    with torch.no_grad():
        if not lora:
            with model.pipeline.unet.disable_adapter(), model.pipeline.text_encoder.disable_adapter():
                out = model.generate(img, mask, prompt, num_inference_steps=50, guidance_scale=gs, generator=g)
        else:
            out = model.generate(img, mask, prompt, num_inference_steps=50, guidance_scale=gs, generator=g)
    o = out.float().clamp(0, 1)[0]
    print(f"  {tag}: nan={torch.isnan(out).any().item()} min={out.min().item():.3f} max={out.max().item():.3f}")
    results.append((tag, o))

run(f"{dtype_name} LoRA gs7.5", 7.5)
run(f"{dtype_name} LoRA gs3", 3.0)
run(f"{dtype_name} LoRA gs1", 1.0)
run(f"{dtype_name} noLoRA gs7.5", 7.5, lora=False)

tiles = [img[0].float()] + [o for _, o in results]
grid = torch.cat([t.cpu() for t in tiles], dim=2)
Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).resize((256 * len(tiles), 256)).save(OUT)
print("saved", OUT, "| tiles: original," + ",".join(t for t, _ in results))
