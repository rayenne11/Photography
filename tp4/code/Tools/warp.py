from __future__ import annotations

import numpy as np
from skimage.transform import ProjectiveTransform, warp


def image_corners_xy(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1],
    ], dtype=np.float64)


def transformed_bounds(img: np.ndarray, H: np.ndarray) -> tuple[float, float, float, float]:
    corners = image_corners_xy(img)
    corners_h = np.column_stack([corners, np.ones(4)])
    warped_h = (H @ corners_h.T).T
    warped = warped_h[:, :2] / warped_h[:, 2:3]
    min_x = np.min(warped[:, 0])
    min_y = np.min(warped[:, 1])
    max_x = np.max(warped[:, 0])
    max_y = np.max(warped[:, 1])
    return min_x, min_y, max_x, max_y


def translation_matrix(tx: float, ty: float) -> np.ndarray:
    return np.array([
        [1.0, 0.0, tx],
        [0.0, 1.0, ty],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def compute_output_canvas(images: list[np.ndarray], homographies_to_ref: list[np.ndarray]) -> tuple[tuple[int, int], np.ndarray]:
    all_bounds = []
    for img, H in zip(images, homographies_to_ref):
        all_bounds.append(transformed_bounds(img, H))

    min_x = min(b[0] for b in all_bounds)
    min_y = min(b[1] for b in all_bounds)
    max_x = max(b[2] for b in all_bounds)
    max_y = max(b[3] for b in all_bounds)

    tx = -min_x if min_x < 0 else 0.0
    ty = -min_y if min_y < 0 else 0.0
    T = translation_matrix(tx, ty)

    out_w = int(np.ceil(max_x + tx + 1))
    out_h = int(np.ceil(max_y + ty + 1))
    return (out_h, out_w), T


def appliqueTransformation(img: np.ndarray, H: np.ndarray, output_shape: tuple[int, int] | None = None,
                           preserve_origin: bool = False, order: int = 1, cval: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    
    if output_shape is None:
        min_x, min_y, max_x, max_y = transformed_bounds(img, H)

        if preserve_origin:
            min_x = min(0.0, min_x)
            min_y = min(0.0, min_y)
            max_x = max(img.shape[1] - 1, max_x)
            max_y = max(img.shape[0] - 1, max_y)

        tx = -min_x if min_x < 0 else 0.0
        ty = -min_y if min_y < 0 else 0.0
        H_final = translation_matrix(tx, ty) @ H
        out_w = int(np.ceil(max_x + tx + 1))
        out_h = int(np.ceil(max_y + ty + 1))
        output_shape = (out_h, out_w)
    else:
        H_final = H

    tf = ProjectiveTransform(H_final)
    warped = warp(
        img,
        inverse_map=tf.inverse,
        output_shape=output_shape,
        order=order,
        mode='constant',
        cval=cval,
        preserve_range=True,
    )
    return warped, H_final


def warp_image_on_canvas(img: np.ndarray, H_to_canvas: np.ndarray, canvas_shape: tuple[int, int],
                         order: int = 1) -> tuple[np.ndarray, np.ndarray]:
    tf = ProjectiveTransform(H_to_canvas)
    warped = warp(
        img,
        inverse_map=tf.inverse,
        output_shape=canvas_shape,
        order=order,
        mode='constant',
        cval=0.0,
        preserve_range=True,
    )
    mask = warp(
        np.ones(img.shape[:2], dtype=np.float64),
        inverse_map=tf.inverse,
        output_shape=canvas_shape,
        order=0,
        mode='constant',
        cval=0.0,
        preserve_range=True,
    )
    mask = mask > 0.5
    return warped, mask.astype(np.float64)
