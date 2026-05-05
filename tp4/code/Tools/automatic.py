from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import SIFT, match_descriptors
from skimage.measure import ransac
from skimage.transform import ProjectiveTransform


def extract_sift(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = rgb2gray(img)
    sift = SIFT()
    sift.detect_and_extract(gray)
    return sift.keypoints, sift.descriptors


def match_sift_descriptors(desc1: np.ndarray, desc2: np.ndarray,
                           max_ratio: float = 0.8, cross_check: bool = True) -> np.ndarray:
    matches = match_descriptors(
        desc1,
        desc2,
        cross_check=cross_check,
        max_ratio=max_ratio,
    )
    return matches


def estimate_homography_sift(img_ref: np.ndarray, img_other: np.ndarray,
                             max_ratio: float = 0.8,
                             residual_threshold: float = 2.0,
                             max_trials: int = 1000) -> dict:
    
    kp_ref, desc_ref = extract_sift(img_ref)
    kp_other, desc_other = extract_sift(img_other)

    if len(kp_ref) == 0 or len(kp_other) == 0:
        raise RuntimeError('Aucun point SIFT détecté sur au moins une des images.')

    matches = match_sift_descriptors(desc_ref, desc_other, max_ratio=max_ratio, cross_check=True)
    if len(matches) < 4:
        raise ValueError('Pas assez d\'appariements pour estimer l\'homographie.')

    pts_ref = kp_ref[matches[:, 0]][:, [1, 0]]
    pts_other = kp_other[matches[:, 1]][:, [1, 0]]

    model_robust, inliers = ransac(
        (pts_other, pts_ref),
        ProjectiveTransform,
        min_samples=4,
        residual_threshold=residual_threshold,
        max_trials=max_trials,
    )

    if model_robust is None:
        raise RuntimeError('RANSAC a échoué à estimer une homographie.')

    return {
        'H': model_robust.params / model_robust.params[2, 2],
        'kp_ref': kp_ref,
        'kp_other': kp_other,
        'matches': matches,
        'inliers': inliers,
        'pts_ref': pts_ref,
        'pts_other': pts_other,
    }
