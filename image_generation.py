import os, math, random
import torch
import numpy as np
import cv2

import matplotlib.pyplot as plt
from PIL import Image



from PIL import Image, ImageDraw, ImageFont, ImageFilter
from diffusers import (StableDiffusionPipeline, StableDiffusionInpaintPipeline, 
                       ControlNetModel, StableDiffusionControlNetPipeline,  UniPCMultistepScheduler)


# set random seed for reproducibility
# Note: this is not a perfect solution for reproducibility, as there are many factors that can affect the results (e.g. hardware, software versions, etc.)
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# arange images in a grid with specified number of columns and background color here bg is white
def to_grid(images, cols = 2, bg=255):
    if isinstance(images, Image.Image):
        images = [images]
    w, h = images[0].size
    rows = math.ceil(len(images) / cols)
    grid = Image.new('RGB', (cols * w, rows * h), color=(bg, bg, bg))
    for i, img in enumerate(images):
        grid.paste(img, (i % cols * w, i // cols * h))
    return grid

device = torch.device("cuda")
print(f"Using device: {device}")
print(torch.version.cuda)
print(torch.cuda.is_available())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dtype = torch.float16 if torch.cuda.is_available() else torch.float32
print(f"Using device: {device}, dtype: {dtype}")

seed_everything(7)

BASE_MODEL = "runwayml/stable-diffusion-v1-5"

# load the Stable Diffusion pipeline
pipe = StableDiffusionPipeline.from_pretrained(BASE_MODEL, torch_dtype=dtype, safety_checker=None).to(device)

pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

if device == 'cuda':
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()


prompt = "a beautiful landscape with mountains, a river, and a sunset, in the style of a digital painting"
negative_prompt = "low quality, blurry, bad anatomy, disfigured, deformed, extra limbs, close up, b&w, weird colors, blurry, duplicate"

img_txt = pipe(prompt, negative_prompt=negative_prompt, height=512, width=768, num_inference_steps=25, guidance_scale=6.5).images[0]

print("Generated image shape:", img_txt.size)


plt.imshow( img_txt)  # display the generated image
plt.axis("off")   # hide axes

plt.show()

LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
pipe.load_lora_weights(LCM_LORA,  device=device)
try:
    pipe.fuse_lora()
    lora_fused = True
except Exception as e:
    lora_fused = False
    print(f"Could not fuse LoRA weights: {e}")

fast_prompt = "a beautiful landscape with mountains, a river, and a sunset, in the style of a digital painting, fast"
fast_images = []
for steps in [4, 6, 8]:
    fast_images.append(pipe(fast_prompt, negative_prompt=negative_prompt, height=768, width=512).images[0])

grid_fast = to_grid(fast_images, cols=3)
print("Lora fused:", lora_fused)
print(fast_images) 
# for i in fast_images:
#     plt.imshow(i)
#     plt.axis("off")
#     plt.show()

W, H = 768, 512

layout = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(layout)
draw.rectangle([40, 80, 340, 460], outline = 'black')
draw.ellipse([430, 110,720, 400], outline = 'black')
draw.line([0, 420, W, 420],fill= 'black', width = 5)

edges = cv2.Canny(np.array(layout), 80, 160)
edges = np.stack([edges]*3, axis = -1)
canny_image = Image.fromarray(edges)

CONTROLNET = "lllyasviel/sd-controlnet-canny"
controlnet = ControlNetModel.from_pretrained(
    CONTROLNET, torch_dtype =dtype,
).to(device)
cn_pipe = StableDiffusionControlNetPipeline.from_pretrained(
    BASE_MODEL,
    controlnet =controlnet,
    torch_dtype = dtype,
    safety_checker = None,
).to(device)
cn_pipe.scheduler = UniPCMultistepScheduler.from_config(cn_pipe.scheduler.config)

if device == 'cuda':
    cn_pipe.enable_attention_slicing()
    cn_pipe.enable_vae_slicing()

cn_prompt = "a beautiful landscape with mountains, a river, and a sunset, in the style of a digital painting, fast"
img_controlnet = cn_pipe(
    prompt = cn_prompt,
    negative_prompt=negative_prompt,
    image = canny_image,
    num_inference_steps=25,
    guidance_scale =6.5,
    controlnet_conditioning_scale=1.0,
).images[0]

plt.imshow(img_controlnet)
plt.axis("off")
plt.show()


mask = Image.new("L", img_controlnet.size, 0)
mask_draw = ImageDraw.Draw(mask)
mask_draw.rectangle([60, 90, 320, 170], fill=255)
mask = mask.filter(ImageFilter.GaussianBlur(2))


inpaint_pipe = StableDiffusionInpaintPipeline.from_pretrained(
   BASE_MODEL,
   torch_dtype=dtype,
   safety_checker=None,
).to(device)


inpaint_pipe.scheduler = UniPCMultistepScheduler.from_config(inpaint_pipe.scheduler.config)


if device == "cuda":
   inpaint_pipe.enable_attention_slicing()
   inpaint_pipe.enable_vae_slicing()


inpaint_prompt = "a glowing neon sign that says 'CAFÉ', cyberpunk style, realistic lighting"


img_inpaint = inpaint_pipe(
   prompt=inpaint_prompt,
   negative_prompt=negative_prompt,
   image=img_controlnet,
   mask_image=mask,
   num_inference_steps=30,
   guidance_scale=7.0,
).images[0]


os.makedirs("outputs", exist_ok=True)
img_txt.save("outputs/text2img.png")
grid_fast.save("outputs/lora_fast_grid.png")
layout.save("outputs/layout.png")
canny_image.save("outputs/canny.png")
img_controlnet.save("outputs/controlnet.png")
mask.save("outputs/mask.png")
img_inpaint.save("outputs/inpaint.png")


print("Saved outputs:", sorted(os.listdir("outputs")))
print("Done.")
print("All images have been generated and saved in the 'outputs' directory.")