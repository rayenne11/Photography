from typing import Dict, List, Tuple

import cv2
import numpy as np

from .config import GLUConfig, OperatorConfig
from .image_ops import apply_operator, compute_lr_size, resize_image
from .types import GLUParameters


def regular_grid_downsample(hr_img: np.ndarray, scale: int) -> np.ndarray:
    h, w = hr_img.shape[:2]
    lr_h, lr_w = compute_lr_size(h, w, scale)
    return resize_image(hr_img, (lr_h, lr_w), interpolation=cv2.INTER_AREA)


def build_hr_to_lr_map(h: int, w: int, lr_h: int, lr_w: int) -> Tuple[np.ndarray, np.ndarray]:
    ys = np.arange(h, dtype=np.float32)
    xs = np.arange(w, dtype=np.float32)
    y_map = np.floor(ys * lr_h / h).astype(np.int32)
    x_map = np.floor(xs * lr_w / w).astype(np.int32)
    y_map = np.clip(y_map, 0, lr_h - 1)
    x_map = np.clip(x_map, 0, lr_w - 1)
    return y_map, x_map


def get_window_coords(center_y: int, center_x: int, lr_h: int, lr_w: int, window_size: int) -> List[Tuple[int, int]]:
    radius = window_size // 2
    coords: List[Tuple[int, int]] = []
    for yy in range(center_y - radius, center_y + radius + 1):
        for xx in range(center_x - radius, center_x + radius + 1):
            y = min(max(yy, 0), lr_h - 1)
            x = min(max(xx, 0), lr_w - 1)
            coords.append((y, x))
    seen = set()
    unique = []
    for c in coords:
        if c not in seen:
            unique.append(c)
            seen.add(c)
    return unique


def weight_projection(ip: np.ndarray, ia: np.ndarray, ib: np.ndarray, epsilon: float) -> float:
    denom = float(np.sum((ia - ib) ** 2) + epsilon)
    numer = float(np.sum((ip - ib) * (ia - ib)))
    return numer / denom


def weight_fast_approx(ip: np.ndarray, ia: np.ndarray, ib: np.ndarray, epsilon: float) -> float:
    da = float(np.linalg.norm(ip - ia))
    db = float(np.linalg.norm(ip - ib))
    w = db / (da + db + epsilon)
    return float(np.clip(w, 0.0, 1.0))


def choose_best_pair_for_pixel(
    ip: np.ndarray,
    window_colors: List[np.ndarray],
    window_coords: List[Tuple[int, int]],
    epsilon: float,
) -> Tuple[Tuple[int, int], Tuple[int, int], float]:
    dists = [float(np.sum((c - ip) ** 2)) for c in window_colors]
    idx_a = int(np.argmin(dists))
    coord_a = window_coords[idx_a]
    color_a = window_colors[idx_a]

    best_err = float("inf")
    best_b = coord_a
    best_w = 1.0

    for coord_b, color_b in zip(window_coords, window_colors):
        w = weight_fast_approx(ip, color_a, color_b, epsilon)
        pred = w * color_a + (1.0 - w) * color_b
        err = float(np.sum((pred - ip) ** 2))
        if err < best_err:
            best_err = err
            best_b = coord_b
            best_w = w

    return coord_a, best_b, best_w


def compute_glu_parameters(hr_src: np.ndarray, lr_src: np.ndarray, cfg: GLUConfig) -> GLUParameters:
    h, w = hr_src.shape[:2]
    lr_h, lr_w = lr_src.shape[:2]
    y_map, x_map = build_hr_to_lr_map(h, w, lr_h, lr_w)

    a_y = np.zeros((h, w), dtype=np.int32)
    a_x = np.zeros((h, w), dtype=np.int32)
    b_y = np.zeros((h, w), dtype=np.int32)
    b_x = np.zeros((h, w), dtype=np.int32)
    weights = np.zeros((h, w), dtype=np.float32)

    for yy in range(h):
        cy = int(y_map[yy])
        for xx in range(w):
            cx = int(x_map[xx])
            ip = hr_src[yy, xx]
            coords = get_window_coords(cy, cx, lr_h, lr_w, cfg.window_size)
            colors = [lr_src[py, px] for py, px in coords]
            coord_a, coord_b, w_ab = choose_best_pair_for_pixel(ip, colors, coords, cfg.epsilon)
            a_y[yy, xx], a_x[yy, xx] = coord_a
            b_y[yy, xx], b_x[yy, xx] = coord_b
            weights[yy, xx] = w_ab

    return GLUParameters(a_y=a_y, a_x=a_x, b_y=b_y, b_x=b_x, w=weights)


def glu_upsample(lr_target: np.ndarray, params: GLUParameters) -> np.ndarray:
    a = lr_target[params.a_y, params.a_x]
    b = lr_target[params.b_y, params.b_x]
    w = params.w[..., None]
    out = w * a + (1.0 - w) * b
    return np.clip(out, 0.0, 1.0)


def self_upsampling_error(hr_src: np.ndarray, lr_src: np.ndarray, params: GLUParameters) -> np.ndarray:
    pred = glu_upsample(lr_src, params)
    err = np.linalg.norm(pred - hr_src, axis=2)
    return err.astype(np.float32)


def connected_components_from_mask(mask: np.ndarray) -> Tuple[int, np.ndarray]:
    mask_u8 = (mask.astype(np.uint8) * 255)
    n_labels, labels = cv2.connectedComponents(mask_u8)
    return n_labels, labels


def optimize_downsample(hr_src: np.ndarray, lr_src_init: np.ndarray, cfg: GLUConfig) -> Tuple[np.ndarray, GLUParameters]:
    hr_h, hr_w = hr_src.shape[:2]
    lr_h, lr_w = lr_src_init.shape[:2]
    y_map, x_map = build_hr_to_lr_map(hr_h, hr_w, lr_h, lr_w)

    lr_src = lr_src_init.copy()
    params = compute_glu_parameters(hr_src, lr_src, cfg)
    error_map = self_upsampling_error(hr_src, lr_src, params)

    for iteration in range(cfg.max_downsample_iterations):
        large_error = error_map > cfg.error_threshold
        if not np.any(large_error):
            if cfg.verbose:
                print(f"  [downsample-opt] converged at iteration {iteration}")
            break

        n_labels, labels = connected_components_from_mask(large_error)
        if cfg.verbose:
            num_regions = max(0, n_labels - 1)
            print(f"  [downsample-opt] iteration {iteration + 1}: {num_regions} error regions")

        changed = False
        for label in range(1, n_labels):
            region_mask = labels == label
            region_indices = np.argwhere(region_mask)
            if region_indices.size == 0:
                continue

            backup_lr = lr_src.copy()
            backup_params = GLUParameters(
                a_y=params.a_y.copy(),
                a_x=params.a_x.copy(),
                b_y=params.b_y.copy(),
                b_x=params.b_x.copy(),
                w=params.w.copy(),
            )
            backup_error = error_map.copy()

            e0 = float(np.sum(error_map[region_mask]))

            candidate_per_lr: Dict[Tuple[int, int], Tuple[int, int, float]] = {}
            for py, px in region_indices:
                qy = int(y_map[py])
                qx = int(x_map[px])
                e = float(error_map[py, px])
                key = (qy, qx)
                prev = candidate_per_lr.get(key)
                if prev is None or e > prev[2]:
                    candidate_per_lr[key] = (int(py), int(px), e)

            for (qy, qx), (py, px, _) in candidate_per_lr.items():
                lr_src[qy, qx] = hr_src[py, px]

            params = compute_glu_parameters(hr_src, lr_src, cfg)
            error_map = self_upsampling_error(hr_src, lr_src, params)
            e1 = float(np.sum(error_map[region_mask]))

            if e1 <= e0:
                changed = True
            else:
                lr_src = backup_lr
                params = backup_params
                error_map = backup_error

        if not changed:
            if cfg.verbose:
                print("  [downsample-opt] no accepted updates, stopping")
            break

    return lr_src, params


def run_glu_pipeline(hr_src: np.ndarray, glu_cfg: GLUConfig, op_cfg: OperatorConfig) -> Dict[str, np.ndarray]:
    ref_target = apply_operator(hr_src, op_cfg)
    lr_src_regular = regular_grid_downsample(hr_src, glu_cfg.scale)

    if glu_cfg.optimize_downsampling:
        lr_src, params = optimize_downsample(hr_src, lr_src_regular, glu_cfg)
    else:
        lr_src = lr_src_regular
        params = compute_glu_parameters(hr_src, lr_src, glu_cfg)

    lr_target = apply_operator(lr_src, op_cfg)

    h, w = hr_src.shape[:2]
    bilinear = resize_image(lr_target, (h, w), interpolation=cv2.INTER_LINEAR)
    bicubic = resize_image(lr_target, (h, w), interpolation=cv2.INTER_CUBIC)
    glu = glu_upsample(lr_target, params)

    return {
        "source_hr": hr_src,
        "reference_hr": ref_target,
        "source_lr": lr_src,
        "target_lr": lr_target,
        "bilinear": bilinear,
        "bicubic": bicubic,
        "glu": glu,
    }
