from __future__ import annotations

import numpy as np
from skimage.transform import ProjectiveTransform, estimate_transform


def normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError('points doit être de taille N x 2')

    mean = points.mean(axis=0)
    std = points.std(axis=0)
    std[std < 1e-12] = 1.0

    sx = 1.0 / std[0]
    sy = 1.0 / std[1]

    T = np.array([
        [sx, 0.0, -sx * mean[0]],
        [0.0, sy, -sy * mean[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    pts_h = np.column_stack([points, np.ones(len(points))])
    pts_norm_h = (T @ pts_h.T).T
    return pts_norm_h, T


def calculerHomographie(im1_pts: np.ndarray, im2_pts: np.ndarray, normalize: bool = True) -> np.ndarray:

    im1_pts = np.asarray(im1_pts, dtype=np.float64)
    im2_pts = np.asarray(im2_pts, dtype=np.float64)

    if im1_pts.shape != im2_pts.shape or im1_pts.shape[1] != 2:
        raise ValueError('im1_pts et im2_pts doivent avoir la même taille N x 2')
    if len(im1_pts) < 4:
        raise ValueError('Il faut au moins 4 correspondances pour estimer une homographie.')

    if normalize:
        p1n_h, T1 = normalize_points(im1_pts)
        p2n_h, T2 = normalize_points(im2_pts)
        p1n = p1n_h[:, :2] / p1n_h[:, 2:3]
        p2n = p2n_h[:, :2] / p2n_h[:, 2:3]
        model = estimate_transform('projective', src=p1n, dst=p2n)
        Hn = model.params
        H = np.linalg.inv(T2) @ Hn @ T1
    else:
        model = estimate_transform('projective', src=im1_pts, dst=im2_pts)
        H = model.params

    H = H / H[2, 2]
    return H


def apply_homography_to_points(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    pts_h = np.column_stack([points, np.ones(len(points))])
    warped_h = (H @ pts_h.T).T
    warped = warped_h[:, :2] / warped_h[:, 2:3]
    return warped


def reprojection_error(src_pts: np.ndarray, dst_pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    pred = apply_homography_to_points(src_pts, H)
    return np.linalg.norm(pred - dst_pts, axis=1)
