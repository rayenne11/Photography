import argparse
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from PIL import Image, ImageDraw, ImageOps

from diffusion_bonus import (
    composite_preserved_pixels,
    expand_canvas_for_outpainting,
    feather_mask,
    generate_image,
    make_image_grid,
    masks_from_boxes,
)

CFG_SCALES = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 40.0, 60.0]


def load_pipeline(model_name: str = "nota-ai/bk-sdm-small-2m"):
    pipe = StableDiffusionPipeline.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe, device


def save_image(path: str | Path, img: Image.Image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def detect_faces_boxes(image: Image.Image, scale_factor: float = 1.1, min_neighbors: int = 5):
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("OpenCV is required for face detection/anonymization.") from exc

    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors)
    return [tuple(map(int, box)) for box in faces]


def parse_points_string(points_str: str | None) -> np.ndarray:
    if not points_str:
        return np.empty((0, 2), dtype=np.int32)

    points = []
    for chunk in points_str.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        xy = chunk.split(",")
        if len(xy) != 2:
            raise ValueError(
                f"Point invalide '{chunk}'. Format attendu: x,y;x,y;..."
            )
        x, y = int(xy[0].strip()), int(xy[1].strip())
        points.append([x, y])

    return np.array(points, dtype=np.int32)


def clamp_points(points: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    if len(points) == 0:
        return points

    w, h = image_size
    pts = points.copy()
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts


def default_positive_points_for_building(image_size: tuple[int, int]) -> np.ndarray:
    w, h = image_size
    pts = np.array(
        [
            [0.18 * w, 0.28 * h],
            [0.22 * w, 0.40 * h],
            [0.24 * w, 0.55 * h],
            [0.22 * w, 0.72 * h],
            [0.14 * w, 0.68 * h],
            [0.12 * w, 0.52 * h],
        ],
        dtype=np.float32,
    )
    return np.round(pts).astype(np.int32)


def default_negative_points_for_building(image_size: tuple[int, int]) -> np.ndarray:
    w, h = image_size
    pts = np.array(
        [
            [0.55 * w, 0.18 * h],  # ciel
            [0.75 * w, 0.72 * h],  # pelouse / passants
            [0.62 * w, 0.42 * h],  # tour de Pise
            [0.92 * w, 0.45 * h],  # fond à droite
        ],
        dtype=np.float32,
    )
    return np.round(pts).astype(np.int32)


def draw_points_overlay(
    image: Image.Image,
    positive_points: np.ndarray,
    negative_points: np.ndarray,
    output_path: str | Path,
):
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)

    r = 7
    for x, y in positive_points:
        draw.ellipse((x - r, y - r, x + r, y + r), fill="lime", outline="black", width=2)

    for x, y in negative_points:
        draw.ellipse((x - r, y - r, x + r, y + r), fill="red", outline="black", width=2)

    save_image(output_path, overlay)


def create_click_mask(
    image: Image.Image,
    output_mask: Path,
    radius: int = 12,
    sam_checkpoint: str | None = None,
    x: int | None = None,
    y: int | None = None,
    positive_points: np.ndarray | None = None,
    negative_points: np.ndarray | None = None,
):
    arr = np.array(image.convert("RGB"))
    h, w = arr.shape[:2]

    if positive_points is None:
        positive_points = np.empty((0, 2), dtype=np.int32)
    if negative_points is None:
        negative_points = np.empty((0, 2), dtype=np.int32)

    positive_points = clamp_points(positive_points, (w, h))
    negative_points = clamp_points(negative_points, (w, h))

    if len(positive_points) == 0 and x is not None and y is not None:
        positive_points = np.array([[x, y]], dtype=np.int32)

    # --- Backend SAM ---
    if sam_checkpoint:
        try:
            from segment_anything import SamPredictor, sam_model_registry

            model_type = "vit_b"
            sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
            predictor = SamPredictor(sam)
            predictor.set_image(arr)

            if len(positive_points) == 0:
                raise ValueError("Aucun point positif fourni pour SAM.")

            point_coords = positive_points
            point_labels = np.ones(len(positive_points), dtype=np.int32)

            if len(negative_points) > 0:
                point_coords = np.vstack([positive_points, negative_points])
                point_labels = np.concatenate([
                    np.ones(len(positive_points), dtype=np.int32),
                    np.zeros(len(negative_points), dtype=np.int32),
                ])

            masks, scores, _ = predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True,
            )

            best = masks[int(np.argmax(scores))].astype(np.uint8) * 255
            mask_img = Image.fromarray(best, mode="L")
            save_image(output_mask, mask_img)
            return mask_img

        except Exception as exc:
            print(f"[WARN] SAM failed, falling back to GrabCut. Reason: {exc}")

    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for automatic mask generation when SAM is unavailable."
        ) from exc

    gc_mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)

    if len(positive_points) == 0:
        raise ValueError(
            "Fallback GrabCut requires at least one positive point or one click."
        )

    px_min = max(0, int(np.min(positive_points[:, 0])) - radius * 6)
    py_min = max(0, int(np.min(positive_points[:, 1])) - radius * 6)
    px_max = min(w - 1, int(np.max(positive_points[:, 0])) + radius * 6)
    py_max = min(h - 1, int(np.max(positive_points[:, 1])) + radius * 6)

    rect = (
        px_min,
        py_min,
        max(1, px_max - px_min),
        max(1, py_max - py_min),
    )

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)

    cv2.grabCut(arr, gc_mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)

    click_r = max(5, radius)
    for px, py in positive_points:
        cv2.circle(gc_mask, (int(px), int(py)), click_r, cv2.GC_FGD, -1)

    for nx, ny in negative_points:
        cv2.circle(gc_mask, (int(nx), int(ny)), click_r, cv2.GC_BGD, -1)

    cv2.grabCut(arr, gc_mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)

    out = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    mask_img = Image.fromarray(out, mode="L")
    save_image(output_mask, mask_img)
    return mask_img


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

    save_image(args.output, final_img)
    print(f"Saved: {args.output}")
    print(f"Generation time: {elapsed:.2f}s")

    if args.save_steps and intermediates:
        steps_dir = Path(args.output).with_suffix("")
        steps_dir = steps_dir.parent / f"{steps_dir.name}_steps"
        steps_dir.mkdir(parents=True, exist_ok=True)
        for idx, img in enumerate(intermediates):
            img.save(steps_dir / f"step_{idx:03d}.png")
        sampled = intermediates[:: max(1, len(intermediates) // 8)]
        grid = make_image_grid(sampled, cols=4)
        save_image(steps_dir.parent / f"{Path(args.output).stem}_steps_grid.png", grid)


def run_cfg_sweep(args):
    pipe, device = load_pipeline(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = []
    for scale in CFG_SCALES:
        generator = torch.Generator(device=device).manual_seed(args.seed)
        img = generate_image(
            pipe=pipe,
            prompt=args.prompt,
            num_inference_steps=args.steps,
            guidance_scale=scale,
            height=args.height,
            width=args.width,
            generator=generator,
        )
        labeled = _add_label(img, f"CFG={scale}")
        save_image(out_dir / f"cfg_{str(scale).replace('.', '_')}.png", labeled)
        images.append(labeled)

    grid = make_image_grid(images, cols=3)
    save_image(out_dir / "cfg_grid.png", grid)


def run_auto_mask(args):
    image = Image.open(args.input).convert("RGB")

    positive_points = parse_points_string(args.positive_points)
    negative_points = parse_points_string(args.negative_points)

    if args.use_default_building_points and len(positive_points) == 0:
        positive_points = default_positive_points_for_building(image.size)

    if args.use_default_building_points and len(negative_points) == 0:
        negative_points = default_negative_points_for_building(image.size)

    x = args.x
    y = args.y

    if len(positive_points) == 0 and (x is None or y is None):
        raise ValueError(
            "Fournissez soit --positive-points, soit --x et --y, "
            "ou activez --use-default-building-points."
        )

    mask = create_click_mask(
        image=image,
        output_mask=Path(args.mask_output),
        radius=args.radius,
        sam_checkpoint=args.sam_checkpoint,
        x=x,
        y=y,
        positive_points=positive_points,
        negative_points=negative_points,
    )

    # Overlay du masque
    overlay_arr = np.array(image).astype(np.uint8)
    mask_arr = np.array(mask.convert("L")) > 0
    overlay_arr[mask_arr] = (
        0.6 * overlay_arr[mask_arr] + 0.4 * np.array([255, 0, 0])
    ).astype(np.uint8)
    overlay = Image.fromarray(overlay_arr)
    save_image(
        Path(args.mask_output).with_name(Path(args.mask_output).stem + "_overlay.png"),
        overlay,
    )

    # Overlay des points
    points_overlay_path = Path(args.mask_output).with_name(
        Path(args.mask_output).stem + "_points.png"
    )
    draw_points_overlay(image, positive_points, negative_points, points_overlay_path)

    print(f"Mask saved: {args.mask_output}")
    print(f"Mask overlay saved: {Path(args.mask_output).with_name(Path(args.mask_output).stem + '_overlay.png')}")
    print(f"Points overlay saved: {points_overlay_path}")

    if args.inpaint_output:
        pipe, device = load_pipeline(args.model)
        generator = torch.Generator(device=device).manual_seed(args.seed)

        img = generate_image(
            pipe=pipe,
            prompt=args.prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            height=args.height,
            width=args.width,
            generator=generator,
            image=image,
            mask=mask,
        )
        save_image(args.inpaint_output, img)
        print(f"Inpainted output saved: {args.inpaint_output}")


def run_anonymize(args):
    image = Image.open(args.input).convert("RGB")
    boxes = detect_faces_boxes(
        image,
        scale_factor=args.scale_factor,
        min_neighbors=args.min_neighbors,
    )
    if not boxes:
        raise RuntimeError("No faces detected.")

    mask = masks_from_boxes(image.size, boxes, expand=args.expand)
    if args.feather_radius > 0:
        mask = feather_mask(mask, radius=args.feather_radius)
    save_image(args.mask_output, mask)

    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    for x, y, w, h in boxes:
        draw.rectangle([x, y, x + w, y + h], outline="red", width=3)
    save_image(Path(args.mask_output).with_name(Path(args.mask_output).stem + "_detections.png"), vis)

    pipe, device = load_pipeline(args.model)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    result = generate_image(
        pipe=pipe,
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.height,
        width=args.width,
        generator=generator,
        image=image,
        mask=mask,
        binary_mask=False if args.feather_radius > 0 else True,
    )
    save_image(args.output, result)
    print(f"Detected {len(boxes)} faces")
    print(f"Anonymized image saved: {args.output}")


def run_compare_feather(args):
    image = Image.open(args.input).convert("RGB")
    binary_mask = Image.open(args.mask).convert("L")
    soft_mask = feather_mask(binary_mask, radius=args.feather_radius)
    save_image(args.soft_mask_output, soft_mask)

    pipe, device = load_pipeline(args.model)
    generator_a = torch.Generator(device=device).manual_seed(args.seed)
    generator_b = torch.Generator(device=device).manual_seed(args.seed)

    bin_img = generate_image(
        pipe=pipe,
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.height,
        width=args.width,
        generator=generator_a,
        image=image,
        mask=binary_mask,
        binary_mask=True,
    )
    soft_img = generate_image(
        pipe=pipe,
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.height,
        width=args.width,
        generator=generator_b,
        image=image,
        mask=soft_mask,
        binary_mask=False,
    )

    save_image(args.binary_output, bin_img)
    save_image(args.soft_output, soft_img)

    grid = make_image_grid(
        [
            _add_label(image, "original"),
            _add_label(binary_mask.convert("RGB"), "binary mask"),
            _add_label(bin_img, "binary result"),
            _add_label(soft_mask.convert("RGB"), "feathered mask"),
            _add_label(soft_img, "feathered result"),
        ],
        cols=3,
    )
    save_image(args.grid_output, grid)


def run_outpaint(args):
    image = Image.open(args.input).convert("RGB")
    expanded, mask = expand_canvas_for_outpainting(
        image,
        left=args.left,
        right=args.right,
        top=args.top,
        bottom=args.bottom,
        fill_mode=args.fill_mode,
    )
    save_image(args.expanded_output, expanded)
    save_image(args.mask_output, mask)

    pipe, device = load_pipeline(args.model)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    result = generate_image(
        pipe=pipe,
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.height,
        width=args.width,
        generator=generator,
        image=expanded,
        mask=mask,
    )
    save_image(args.output, result)


def _add_label(img: Image.Image, text: str) -> Image.Image:
    canvas = ImageOps.expand(img.convert("RGB"), border=(0, 0, 0, 40), fill="white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, img.height + 8), text, fill="black")
    return canvas


def build_parser():
    parser = argparse.ArgumentParser(description="TP5 bonus utilities")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="nota-ai/bk-sdm-small-2m")
    common.add_argument("--prompt", type=str, default="a realistic continuation of the scene")
    common.add_argument("--steps", type=int, default=25)
    common.add_argument("--guidance", type=float, default=7.5)
    common.add_argument("--height", type=int, default=512)
    common.add_argument("--width", type=int, default=512)
    common.add_argument("--seed", type=int, default=42)

    p_single = subparsers.add_parser("single", parents=[common])
    p_single.add_argument("--input", type=str)
    p_single.add_argument("--mask", type=str)
    p_single.add_argument("--output", type=str, default="example.png")
    p_single.add_argument("--save-steps", action="store_true")
    p_single.set_defaults(func=run_single)

    p_cfg = subparsers.add_parser("cfg", parents=[common])
    p_cfg.add_argument("--output-dir", type=str, default="outputs/cfg")
    p_cfg.set_defaults(func=run_cfg_sweep)

    p_auto = subparsers.add_parser("auto-mask", parents=[common])
    p_auto.add_argument("--input", required=True)

    p_auto.add_argument("--x", type=int, default=None)
    p_auto.add_argument("--y", type=int, default=None)

    p_auto.add_argument(
        "--positive-points",
        type=str,
        default=None,
        help='Ex: "250,260;230,420;270,580"',
    )
    p_auto.add_argument(
        "--negative-points",
        type=str,
        default=None,
        help='Ex: "700,200;900,700"',
    )
    p_auto.add_argument(
        "--use-default-building-points",
        action="store_true",
        help="Utilise un ensemble de points par défaut pratique pour segmenter un grand bâtiment.",
    )

    p_auto.add_argument("--radius", type=int, default=12)
    p_auto.add_argument("--sam-checkpoint", type=str, default=None)
    p_auto.add_argument("--mask-output", type=str, required=True)
    p_auto.add_argument("--inpaint-output", type=str, default=None)
    p_auto.set_defaults(func=run_auto_mask)

    p_anon = subparsers.add_parser("anonymize", parents=[common])
    p_anon.add_argument("--input", required=True)
    p_anon.add_argument("--output", required=True)
    p_anon.add_argument("--mask-output", required=True)
    p_anon.add_argument("--scale-factor", type=float, default=1.1)
    p_anon.add_argument("--min-neighbors", type=int, default=5)
    p_anon.add_argument("--expand", type=float, default=0.2)
    p_anon.add_argument("--feather-radius", type=float, default=6.0)
    p_anon.set_defaults(func=run_anonymize)

    p_feather = subparsers.add_parser("compare-feather", parents=[common])
    p_feather.add_argument("--input", required=True)
    p_feather.add_argument("--mask", required=True)
    p_feather.add_argument("--binary-output", required=True)
    p_feather.add_argument("--soft-output", required=True)
    p_feather.add_argument("--soft-mask-output", required=True)
    p_feather.add_argument("--grid-output", required=True)
    p_feather.add_argument("--feather-radius", type=float, default=8.0)
    p_feather.set_defaults(func=run_compare_feather)

    p_out = subparsers.add_parser("outpaint", parents=[common])
    p_out.add_argument("--input", required=True)
    p_out.add_argument("--output", required=True)
    p_out.add_argument("--expanded-output", required=True)
    p_out.add_argument("--mask-output", required=True)
    p_out.add_argument("--left", type=int, default=128)
    p_out.add_argument("--right", type=int, default=128)
    p_out.add_argument("--top", type=int, default=0)
    p_out.add_argument("--bottom", type=int, default=0)
    p_out.add_argument("--fill-mode", choices=["edge", "black"], default="edge")
    p_out.set_defaults(func=run_outpaint)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()