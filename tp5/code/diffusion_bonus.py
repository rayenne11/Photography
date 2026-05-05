import math
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageFilter
from tqdm.auto import tqdm


def _pil_mask_to_float(mask: Image.Image, width: int, height: int, binary: bool = True) -> np.ndarray:
    mask = mask.resize((width, height), Image.Resampling.NEAREST if binary else Image.Resampling.LANCZOS)
    arr = np.array(mask.convert("L")).astype(np.float32) / 255.0
    if binary:
        arr = (arr >= 0.5).astype(np.float32)
    return arr


@torch.no_grad()
def generate_image(
    pipe,
    prompt: str,
    num_inference_steps: int = 25,
    guidance_scale: float = 7.5,
    height: int = 512,
    width: int = 512,
    generator: torch.Generator | None = None,
    image: Optional[Image.Image] = None,
    mask: Optional[Image.Image] = None,
    return_intermediates: bool = False,
    binary_mask: bool = True,
    final_pixel_composite: bool = True,
):
    
    device = pipe.device

    text_inputs = pipe.tokenizer(
        prompt,
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_embeddings = pipe.text_encoder(text_inputs.input_ids.to(device))[0]

    uncond_inputs = pipe.tokenizer(
        [""],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        return_tensors="pt",
    )
    uncond_embeddings = pipe.text_encoder(uncond_inputs.input_ids.to(device))[0]
    prompt_embeds = torch.cat([uncond_embeddings, text_embeddings], dim=0)

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    latents = torch.randn(
        (1, pipe.unet.config.in_channels, height // 8, width // 8),
        generator=generator,
        device=device,
        dtype=text_embeddings.dtype,
    )
    latents = latents * pipe.scheduler.init_noise_sigma

    init_latents_orig = None
    mask_latent = None
    fixed_noise = None
    orig_rgb_resized = None
    mask_img_resized = None

    if (image is None) ^ (mask is None):
        raise ValueError("For inpainting, provide either both image and mask or neither.")

    if image is not None and mask is not None:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        mask_img_resized = mask.resize((width, height), Image.Resampling.LANCZOS if not binary_mask else Image.Resampling.NEAREST)
        orig_rgb_resized = image.convert("RGB")

        img_array = np.array(orig_rgb_resized).astype(np.float32) / 127.5 - 1.0
        img_tensor = (
            torch.from_numpy(img_array)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=text_embeddings.dtype)
        )

        init_latents_orig = pipe.vae.encode(img_tensor).latent_dist.sample(generator=generator)
        init_latents_orig = init_latents_orig * pipe.vae.config.scaling_factor

        mask_array = _pil_mask_to_float(mask_img_resized, width, height, binary=binary_mask)
        mask_tensor = (
            torch.from_numpy(mask_array)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device=device, dtype=text_embeddings.dtype)
        )
        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(height // 8, width // 8),
            mode="bilinear" if not binary_mask else "nearest",
            align_corners=False if not binary_mask else None,
        )
        if not binary_mask:
            mask_latent = mask_latent.clamp(0.0, 1.0)

        fixed_noise = torch.randn(
            init_latents_orig.shape,
            generator=generator,
            device=device,
            dtype=init_latents_orig.dtype,
        )

        t0 = timesteps[0]
        t0_tensor = torch.tensor([t0.item()], device=device)
        noisy_orig_latents = pipe.scheduler.add_noise(init_latents_orig, fixed_noise, t0_tensor)
        latents = (1.0 - mask_latent) * noisy_orig_latents + mask_latent * latents

    intermediates = []

    for i, t in enumerate(tqdm(timesteps, desc="Denoising")):
        latent_model_input = torch.cat([latents] * 2, dim=0)
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

        noise_pred = pipe.unet(
            latent_model_input,
            t,
            encoder_hidden_states=prompt_embeds,
        ).sample

        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

        if init_latents_orig is not None and mask_latent is not None:
            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
            else:
                t_prev = torch.tensor(0, device=device, dtype=timesteps.dtype)
            t_prev_tensor = torch.tensor([t_prev.item()], device=device)
            noisy_orig_latents = pipe.scheduler.add_noise(init_latents_orig, fixed_noise, t_prev_tensor)
            latents = (1.0 - mask_latent) * noisy_orig_latents + mask_latent * latents

        if return_intermediates:
            intermediates.append(_decode_latents_to_pil(pipe, latents))

    final_image = _decode_latents_to_pil(pipe, latents)

    if final_pixel_composite and orig_rgb_resized is not None and mask_img_resized is not None:
        final_image = composite_preserved_pixels(orig_rgb_resized, final_image, mask_img_resized)

    if return_intermediates:
        return final_image, intermediates
    return final_image


@torch.no_grad()
def _decode_latents_to_pil(pipe, latents: torch.Tensor) -> Image.Image:
    latents = latents / pipe.vae.config.scaling_factor
    image = pipe.vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).float().numpy()
    return pipe.numpy_to_pil(image)[0]


def composite_preserved_pixels(original: Image.Image, generated: Image.Image, mask: Image.Image) -> Image.Image:
    original = original.convert("RGB")
    generated = generated.convert("RGB").resize(original.size, Image.Resampling.LANCZOS)
    mask_arr = np.array(mask.convert("L")).astype(np.float32) / 255.0
    mask_arr = np.clip(mask_arr, 0.0, 1.0)[..., None]
    orig_arr = np.array(original).astype(np.float32)
    gen_arr = np.array(generated).astype(np.float32)
    out = (1.0 - mask_arr) * orig_arr + mask_arr * gen_arr
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def feather_mask(mask: Image.Image, radius: float = 8.0) -> Image.Image:
    return mask.convert("L").filter(ImageFilter.GaussianBlur(radius=radius))


def expand_canvas_for_outpainting(
    image: Image.Image,
    left: int = 0,
    right: int = 0,
    top: int = 0,
    bottom: int = 0,
    fill_mode: str = "edge",
) -> tuple[Image.Image, Image.Image]:
    image = image.convert("RGB")
    w, h = image.size
    new_w = w + left + right
    new_h = h + top + bottom

    if fill_mode == "black":
        canvas = Image.new("RGB", (new_w, new_h), color=(0, 0, 0))
    else:
        arr = np.array(image)
        canvas_arr = np.pad(arr, ((top, bottom), (left, right), (0, 0)), mode="edge")
        canvas = Image.fromarray(canvas_arr)

    canvas.paste(image, (left, top))

    mask = Image.new("L", (new_w, new_h), color=255)
    interior = Image.new("L", (w, h), color=0)
    mask.paste(interior, (left, top))
    return canvas, mask


def masks_from_boxes(image_size: tuple[int, int], boxes: Sequence[tuple[int, int, int, int]], expand: float = 0.15) -> Image.Image:
    w, h = image_size
    mask = Image.new("L", (w, h), color=0)
    arr = np.array(mask)
    for (x, y, bw, bh) in boxes:
        dx = int(bw * expand)
        dy = int(bh * expand)
        x1 = max(0, x - dx)
        y1 = max(0, y - dy)
        x2 = min(w, x + bw + dx)
        y2 = min(h, y + bh + dy)
        arr[y1:y2, x1:x2] = 255
    return Image.fromarray(arr)


def make_image_grid(images: list[Image.Image], cols: int = 4, padding: int = 8) -> Image.Image:
    if not images:
        raise ValueError("Image list is empty.")
    w, h = images[0].size
    rows = math.ceil(len(images) / cols)
    grid = Image.new(
        "RGB",
        (cols * w + (cols - 1) * padding, rows * h + (rows - 1) * padding),
        color=(255, 255, 255),
    )
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        x = c * (w + padding)
        y = r * (h + padding)
        grid.paste(img.resize((w, h)), (x, y))
    return grid
