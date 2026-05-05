import math
from typing import Optional

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm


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
):
    """
    Convention du masque :
    - blanc (1)  -> région à régénérer
    - noir  (0)  -> région à conserver
    """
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

    # Scheduler
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    # Latents initiaux 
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

    if (image is None) ^ (mask is None):
        raise ValueError("Pour l'inpainting, fournissez soit image+mask, soit aucun des deux.")

    if image is not None and mask is not None:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        mask = mask.resize((width, height), Image.Resampling.NEAREST)

        img_array = np.array(image.convert("RGB")).astype(np.float32) / 127.5 - 1.0
        img_tensor = (
            torch.from_numpy(img_array)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=text_embeddings.dtype)
        )

        init_latents_orig = pipe.vae.encode(img_tensor).latent_dist.sample(generator=generator)
        init_latents_orig = init_latents_orig * pipe.vae.config.scaling_factor

        mask_array = np.array(mask.convert("L")).astype(np.float32) / 255.0
        mask_array = (mask_array >= 0.5).astype(np.float32)
        mask_tensor = (
            torch.from_numpy(mask_array)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device=device, dtype=text_embeddings.dtype)
        )
        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(height // 8, width // 8),
            mode="nearest",
        )

        # Bruit fixe 
        fixed_noise = torch.randn_like(init_latents_orig, generator=generator)

        t0 = timesteps[0]
        t0_tensor = torch.tensor([t0.item()], device=device)
        noisy_orig_latents = pipe.scheduler.add_noise(init_latents_orig, fixed_noise, t0_tensor)
        latents = (1.0 - mask_latent) * noisy_orig_latents + mask_latent * latents

    intermediates = []

    # débruitage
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

        # Inpainting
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


def make_image_grid(images: list[Image.Image], cols: int = 4, padding: int = 8) -> Image.Image:
    if not images:
        raise ValueError("La liste d'images est vide.")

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
