from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import csv

from .config import GLUConfig, Metrics, OperatorConfig
from .glu_core import run_glu_pipeline
from .image_ops import resize_image
from .io_utils import imread_rgb, imwrite_rgb
from .metrics_utils import compute_metrics, make_comparison_canvas


def save_metrics_csv(rows: List[Dict[str, object]], csv_path: Path) -> None:

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "method",
                "psnr",
                "ssim",
                "scale",
                "operator",
                "optimize_downsampling",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def summarize_metrics(rows: List[Dict[str, object]]) -> Dict[str, Metrics]:
    groups: Dict[str, List[Tuple[float, float]]] = {}
    for row in rows:
        method = str(row["method"])
        groups.setdefault(method, []).append((float(row["psnr"]), float(row["ssim"])))

    summary: Dict[str, Metrics] = {}
    for method, values in groups.items():
        psnr_vals = [v[0] for v in values]
        ssim_vals = [v[1] for v in values]
        summary[method] = Metrics(psnr=float(np.mean(psnr_vals)), ssim=float(np.mean(ssim_vals)))
    return summary


def process_image(image_path: Path, output_dir: Path, glu_cfg: GLUConfig, op_cfg: OperatorConfig) -> List[Dict[str, object]]:
    print(f"\nProcessing: {image_path.name}")
    img = imread_rgb(image_path)
    outputs = run_glu_pipeline(img, glu_cfg, op_cfg)
    ref = outputs["reference_hr"]

    image_out_dir = output_dir / image_path.stem
    image_out_dir.mkdir(parents=True, exist_ok=True)

    imwrite_rgb(image_out_dir / "01_source_hr.png", outputs["source_hr"])
    imwrite_rgb(image_out_dir / "02_reference_hr.png", ref)
    imwrite_rgb(image_out_dir / "03_source_lr.png", resize_image(outputs["source_lr"], outputs["source_hr"].shape[:2], cv2.INTER_NEAREST))
    imwrite_rgb(image_out_dir / "04_target_lr.png", resize_image(outputs["target_lr"], outputs["source_hr"].shape[:2], cv2.INTER_NEAREST))
    imwrite_rgb(image_out_dir / "05_bilinear.png", outputs["bilinear"])
    imwrite_rgb(image_out_dir / "06_bicubic.png", outputs["bicubic"])
    imwrite_rgb(image_out_dir / "07_glu.png", outputs["glu"])

    methods = ["bilinear", "bicubic", "glu"]
    rows: List[Dict[str, object]] = []
    viz_items = [("Source HR", outputs["source_hr"]), ("Reference", ref)]

    for method in methods:
        metric = compute_metrics(ref, outputs[method])
        print(f"  {method:8s} | PSNR = {metric.psnr:.3f} | SSIM = {metric.ssim:.4f}")
        rows.append(
            {
                "image": image_path.name,
                "method": method,
                "psnr": metric.psnr,
                "ssim": metric.ssim,
                "scale": glu_cfg.scale,
                "operator": op_cfg.mode,
                "optimize_downsampling": glu_cfg.optimize_downsampling,
            }
        )
        viz_items.append((f"{method} ({metric.psnr:.2f}/{metric.ssim:.3f})", outputs[method]))

    canvas = make_comparison_canvas(viz_items)
    imwrite_rgb(image_out_dir / "comparison.png", canvas)
    return rows
