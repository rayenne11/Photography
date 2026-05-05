import time
import numpy as np
from skimage.color import rgb2gray
from skimage.feature import (
    SIFT,
    ORB,
    BRIEF,
    corner_harris,
    corner_peaks,
    match_descriptors
)
from skimage.measure import ransac
from skimage.transform import ProjectiveTransform


def _to_gray(img):
    return rgb2gray(img) if img.ndim == 3 else img


def run_sift(img1, img2):
    gray1 = _to_gray(img1)
    gray2 = _to_gray(img2)

    t0 = time.time()
    sift1 = SIFT()
    sift1.detect_and_extract(gray1)

    sift2 = SIFT()
    sift2.detect_and_extract(gray2)
    t1 = time.time()

    matches = match_descriptors(
        sift1.descriptors,
        sift2.descriptors,
        max_ratio=0.75,
        cross_check=True
    )

    pts1 = sift1.keypoints[matches[:, 0]][:, ::-1]
    pts2 = sift2.keypoints[matches[:, 1]][:, ::-1]

    inliers_count = 0
    if len(pts1) >= 4:
        _, inliers = ransac(
            (pts1, pts2),
            ProjectiveTransform,
            min_samples=4,
            residual_threshold=3,
            max_trials=2000
        )
        inliers_count = int(np.sum(inliers))

    return {
        "method": "SIFT",
        "n_kp_1": len(sift1.keypoints),
        "n_kp_2": len(sift2.keypoints),
        "n_matches": len(matches),
        "n_inliers": inliers_count,
        "time_sec": t1 - t0
    }


def run_orb(img1, img2):
    gray1 = _to_gray(img1)
    gray2 = _to_gray(img2)

    t0 = time.time()
    orb1 = ORB(n_keypoints=1500, fast_threshold=0.05)
    orb1.detect_and_extract(gray1)

    orb2 = ORB(n_keypoints=1500, fast_threshold=0.05)
    orb2.detect_and_extract(gray2)
    t1 = time.time()

    matches = match_descriptors(
        orb1.descriptors,
        orb2.descriptors,
        cross_check=True
    )

    pts1 = orb1.keypoints[matches[:, 0]][:, ::-1]
    pts2 = orb2.keypoints[matches[:, 1]][:, ::-1]

    inliers_count = 0
    if len(pts1) >= 4:
        _, inliers = ransac(
            (pts1, pts2),
            ProjectiveTransform,
            min_samples=4,
            residual_threshold=3,
            max_trials=2000
        )
        inliers_count = int(np.sum(inliers))

    return {
        "method": "ORB",
        "n_kp_1": len(orb1.keypoints),
        "n_kp_2": len(orb2.keypoints),
        "n_matches": len(matches),
        "n_inliers": inliers_count,
        "time_sec": t1 - t0
    }


def run_harris_brief(img1, img2):
    gray1 = _to_gray(img1)
    gray2 = _to_gray(img2)

    t0 = time.time()

    kp1 = corner_peaks(corner_harris(gray1), min_distance=5, threshold_rel=0.01)
    kp2 = corner_peaks(corner_harris(gray2), min_distance=5, threshold_rel=0.01)

    brief1 = BRIEF(patch_size=31)
    brief1.extract(gray1, kp1)

    brief2 = BRIEF(patch_size=31)
    brief2.extract(gray2, kp2)

    pts1_all = kp1[brief1.mask]
    pts2_all = kp2[brief2.mask]

    desc1 = brief1.descriptors
    desc2 = brief2.descriptors

    t1 = time.time()

    matches = match_descriptors(desc1, desc2, cross_check=True)

    pts1 = pts1_all[matches[:, 0]][:, ::-1]
    pts2 = pts2_all[matches[:, 1]][:, ::-1]

    inliers_count = 0
    if len(pts1) >= 4:
        _, inliers = ransac(
            (pts1, pts2),
            ProjectiveTransform,
            min_samples=4,
            residual_threshold=3,
            max_trials=2000
        )
        inliers_count = int(np.sum(inliers))

    return {
        "method": "Harris+BRIEF",
        "n_kp_1": len(pts1_all),
        "n_kp_2": len(pts2_all),
        "n_matches": len(matches),
        "n_inliers": inliers_count,
        "time_sec": t1 - t0
    }


def compare_feature_methods(img1, img2):
    results = []
    results.append(run_sift(img1, img2))
    results.append(run_orb(img1, img2))
    results.append(run_harris_brief(img1, img2))
    return results