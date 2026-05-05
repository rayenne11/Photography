import argparse
import time
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from PIL import Image, ImageOps, ImageDraw

from diffusion_completed import generate_image, make_image_grid

CFG_SCALES = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 40.0, 60.0]


def load_pipeline(model_name: str = "nota-ai/bk-sdm-small-2m"):
    pipe = StableDiffusionPipeline.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe, device


def run_single(args):
    pipe, device = load_pipeline(args.model)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    input_image = Image.open(args.input).convert("RGB") if args.input else None
    mask_image = Image.open(args.mask).convert("L") if args.mask else None

    start = time.perf_counter()
    result = generate_image(
        pipe=pipe,
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.height,
        width=args.width,
        generator=generator,
        image=input_image,
        mask=mask_image,
        return_intermediates=args.save_steps,
    )
    elapsed = time.perf_counter() - start

    if args.save_steps:
        final_img, intermediates = result
    else:
        final_img = result
        intermediates = []

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_path)
    print(f"Image sauvegardée: {out_path}")
    print(f"Temps de génération: {elapsed:.2f} s")

    if args.save_steps and intermediates:
        steps_dir = out_path.parent / f"{out_path.stem}_steps"
        steps_dir.mkdir(parents=True, exist_ok=True)
        for idx, img in enumerate(intermediates):
            img.save(steps_dir / f"step_{idx:03d}.png")

        chosen = _sample_intermediates(intermediates, count=min(8, len(intermediates)))
        step_grid = make_image_grid(chosen, cols=4)
        step_grid.save(out_path.parent / f"{out_path.stem}_steps_grid.png")
        print(f"Étapes intermédiaires sauvegardées dans: {steps_dir}")


def run_cfg_sweep(args):
    pipe, device = load_pipeline(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = []
    for scale in CFG_SCALES:
        generator = torch.Generator(device=device).manual_seed(args.seed)
        start = time.perf_counter()
        img = generate_image(
            pipe=pipe,
            prompt=args.prompt,
            num_inference_steps=args.steps,
            guidance_scale=scale,
            height=args.height,
            width=args.width,
            generator=generator,
        )
        elapsed = time.perf_counter() - start
        labeled = _add_label(img, f"CFG={scale}\n{elapsed:.1f}s")
        labeled.save(out_dir / f"cfg_{str(scale).replace('.', '_')}.png")
        images.append(labeled)
        print(f"CFG={scale:<4} terminé en {elapsed:.2f} s")

    grid = make_image_grid(images, cols=3)
    grid_path = out_dir / "cfg_grid.png"
    grid.save(grid_path)
    print(f"Grille CFG sauvegardée: {grid_path}")


def _sample_intermediates(images, count=8):
    if len(images) <= count:
        return images
    indices = torch.linspace(0, len(images) - 1, steps=count).round().long().tolist()
    return [images[i] for i in indices]


def _add_label(img: Image.Image, text: str) -> Image.Image:
    canvas = ImageOps.expand(img.convert("RGB"), border=(0, 0, 0, 40), fill="white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, img.height + 8), text, fill="black")
    return canvas


def build_parser():
    parser = argparse.ArgumentParser(description="TP5 - Diffusion / CFG / Inpainting")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="nota-ai/bk-sdm-small-2m")
    common.add_argument("--prompt", type=str, default="a horse on Mars")
    common.add_argument("--steps", type=int, default=10)
    common.add_argument("--guidance", type=float, default=7.5)
    common.add_argument("--height", type=int, default=512)
    common.add_argument("--width", type=int, default=512)
    common.add_argument("--seed", type=int, default=42)

    p_single = subparsers.add_parser("single", parents=[common], help="Génération simple/inpainting")
    p_single.add_argument("--input", type=str, default=None, help="Image d'entrée pour l'inpainting")
    p_single.add_argument("--mask", type=str, default=None, help="Masque d'entrée pour l'inpainting")
    p_single.add_argument("--output", type=str, default="example.png")
    p_single.add_argument("--save-steps", action="store_true", help="Sauvegarder les étapes intermédiaires")
    p_single.set_defaults(func=run_single)

    p_cfg = subparsers.add_parser("cfg", parents=[common], help="Balayage des guidance scales")
    p_cfg.add_argument("--output-dir", type=str, default="outputs/cfg")
    p_cfg.set_defaults(func=run_cfg_sweep)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
