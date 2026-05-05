from typing import List, Tuple

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from .config import Metrics


def compute_metrics(reference: np.ndarray, pred: np.ndarray) -> Metrics:
    ref = np.clip(reference, 0.0, 1.0)
    out = np.clip(pred, 0.0, 1.0)
    psnr = peak_signal_noise_ratio(ref, out, data_range=1.0)
    ssim = structural_similarity(ref, out, data_range=1.0, channel_axis=2)
    return Metrics(psnr=float(psnr), ssim=float(ssim))


def make_comparison_canvas(items: List[Tuple[str, np.ndarray]], margin: int = 16, title_h: int = 42) -> np.ndarray:
    if not items:
        raise ValueError("No items to visualize.")
    h, w, _ = items[0][1].shape
    canvas_h = h + title_h + 2 * margin
    canvas_w = len(items) * (w + margin) + margin
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.float32)

    for i, (title, img) in enumerate(items):
        x0 = margin + i * (w + margin)
        y0 = margin + title_h
        canvas[y0:y0 + h, x0:x0 + w] = np.clip(img, 0.0, 1.0)

        canvas_uint8 = (canvas * 255).astype(np.uint8)
        cv2.putText(
            canvas_uint8,
            title,
            (x0, margin + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        canvas = canvas_uint8.astype(np.float32) / 255.0
    return canvas
