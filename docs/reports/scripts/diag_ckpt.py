import sys, os
sys.path.insert(0, os.path.expanduser("~/DefectFill"))
import torch, numpy as np
from PIL import Image
from model import DefectFillModel
from utils import load_checkpoint
OUT=sys.argv[1]; obj, dt, idx = sys.argv[2], sys.argv[3], int(sys.argv[4])
root=os.path.expanduser(f"~/DefectFill/outputs/flux_mvtec7/{obj}/{dt}/checkpoints")
gen_dir=os.path.expanduser(f"~/DefectFill/outputs/generated/flux_mvtec7/{obj}/{dt}")
def load(p, mode):
    a=torch.from_numpy(np.array(Image.open(p).convert(mode).resize((512,512)))).float()/255.0
    return a.permute(2,0,1) if a.ndim==3 else a[None]
img=load(f"{gen_dir}/{idx:04d}_original.png","RGB")[None].cuda().half()
mask=(load(f"{gen_dir}/{idx:04d}_mask.png","L")[None]>0.5).float().cuda().half()
model=DefectFillModel(device="cuda", torch_dtype=torch.float16)
prompt=f"A {obj.replace('_',' ')} with sks"
rows=[]
for step in ["500","1000","final"]:
    load_checkpoint(model,None,f"{root}/checkpoint_{step}.pt")
    model.pipeline.unet.eval(); model.pipeline.text_encoder.eval()
    row=[img[0].float()]
    for gs in [1.0,2.0,4.0,7.5]:
        g=torch.Generator(device="cuda").manual_seed(0)
        with torch.no_grad():
            out=model.generate(img,mask,prompt,num_inference_steps=50,guidance_scale=gs,generator=g)
        row.append(out.float().clamp(0,1)[0])
    rows.append(torch.cat([r.cpu() for r in row],dim=2))
grid=torch.cat(rows,dim=1)
Image.fromarray((grid.permute(1,2,0).numpy()*255).astype(np.uint8)).resize((5*200,3*200)).save(OUT)
print("rows: step 500/1000/final, cols: original, gs 1/2/4/7.5")
