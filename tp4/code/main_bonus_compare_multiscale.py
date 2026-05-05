import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from skimage.io import imread, imsave
from skimage.color import rgb2gray
from skimage.feature import corner_harris, corner_peaks, BRIEF, match_descriptors
from skimage.measure import ransac
from skimage.transform import ProjectiveTransform, rescale
from skimage.util import img_as_float


def detect_single_scale_harris_brief(
    img,
    min_distance=5,
    threshold_rel=0.01,
    brief_patch_size=31
):
    
    gray = rgb2gray(img) if img.ndim == 3 else img

    corners_resp = corner_harris(gray)
    corners = corner_peaks(
        corners_resp,
        min_distance=min_distance,
        threshold_rel=threshold_rel
    )

    if len(corners) == 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 256), dtype=bool)
        )

    extractor = BRIEF(patch_size=brief_patch_size)
    extractor.extract(gray, corners)

    valid_kp = corners[extractor.mask]
    valid_desc = extractor.descriptors

    if len(valid_kp) == 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 256), dtype=bool)
        )

    keypoints_xy = valid_kp[:, ::-1].astype(np.float64)  # (x, y)
    return keypoints_xy, valid_desc


def detect_multiscale_harris_brief(
    img,
    scales=(1.0, 0.75, 0.5),
    min_distance=5,
    threshold_rel=0.01,
    brief_patch_size=31
):
    
    gray = rgb2gray(img) if img.ndim == 3 else img

    all_keypoints = []
    all_descriptors = []
    all_scales = []

    for s in scales:
        if s == 1.0:
            img_s = gray
        else:
            img_s = rescale(
                gray,
                s,
                anti_aliasing=True,
                preserve_range=True
            )

        corners_resp = corner_harris(img_s)
        corners = corner_peaks(
            corners_resp,
            min_distance=min_distance,
            threshold_rel=threshold_rel
        )

        if len(corners) == 0:
            continue

        extractor = BRIEF(patch_size=brief_patch_size)
        extractor.extract(img_s, corners)

        valid_kp = corners[extractor.mask]
        valid_desc = extractor.descriptors

        if len(valid_kp) == 0:
            continue

        kp_xy = valid_kp[:, ::-1].astype(np.float64) / s 

        all_keypoints.append(kp_xy)
        all_descriptors.append(valid_desc)
        all_scales.append(np.full(len(kp_xy), s, dtype=np.float64))

    if len(all_keypoints) == 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 256), dtype=bool),
            np.empty((0,), dtype=np.float64)
        )

    keypoints_xy = np.vstack(all_keypoints)
    descriptors = np.vstack(all_descriptors)
    scales_used = np.concatenate(all_scales)

    return keypoints_xy, descriptors, scales_used


def match_and_estimate_homography(kp1, desc1, kp2, desc2, residual_threshold=3.0, max_trials=2000):
    if len(desc1) == 0 or len(desc2) == 0:
        return np.empty((0, 2), dtype=int), None, None

    matches = match_descriptors(desc1, desc2, cross_check=True)

    if len(matches) < 4:
        return matches, None, None

    pts1 = kp1[matches[:, 0]]
    pts2 = kp2[matches[:, 1]]

    try:
        model, inliers = ransac(
            (pts1, pts2),
            ProjectiveTransform,
            min_samples=4,
            residual_threshold=residual_threshold,
            max_trials=max_trials
        )
        H = model.params
        return matches, inliers, H
    except Exception:
        return matches, None, None


def draw_matches(img1, img2, kp1, kp2, matches, inliers=None, max_lines=80):
    img1 = img_as_float(img1)
    img2 = img_as_float(img2)

    if img1.ndim == 2:
        img1 = np.stack([img1, img1, img1], axis=-1)
    if img2.ndim == 2:
        img2 = np.stack([img2, img2, img2], axis=-1)

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    H = max(h1, h2)
    W = w1 + w2

    canvas = np.ones((H, W, 3), dtype=np.float64)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:w1 + w2] = img2

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(canvas)
    ax.axis("off")

    if inliers is None:
        selected = np.arange(len(matches))
    else:
        selected = np.where(inliers)[0]

    if len(selected) > max_lines:
        selected = selected[:max_lines]

    for idx in selected:
        i, j = matches[idx]
        x1, y1 = kp1[i]
        x2, y2 = kp2[j]
        ax.plot([x1, x2 + w1], [y1, y2], linewidth=0.8)
        ax.scatter([x1, x2 + w1], [y1, y2], s=12)

    return fig


def save_text_report(path, report_dict):
    with open(path, "w", encoding="utf-8") as f:
        for section, values in report_dict.items():
            f.write(f"{section}\n")
            f.write("-" * len(section) + "\n")
            for k, v in values.items():
                f.write(f"{k}: {v}\n")
            f.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img1", required=True, help="Première image")
    parser.add_argument("--img2", required=True, help="Deuxième image")
    parser.add_argument("--output", required=True, help="Dossier de sortie")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    img1 = imread(args.img1)
    img2 = imread(args.img2)

    # -----------------------------
    # Mono-échelle
    # -----------------------------
    kp1_single, desc1_single = detect_single_scale_harris_brief(img1)
    kp2_single, desc2_single = detect_single_scale_harris_brief(img2)

    matches_single, inliers_single, H_single = match_and_estimate_homography(
        kp1_single, desc1_single, kp2_single, desc2_single
    )

    n_inliers_single = 0 if inliers_single is None else int(np.sum(inliers_single))

    # -----------------------------
    # Multi-échelle
    # -----------------------------
    kp1_multi, desc1_multi, scales1 = detect_multiscale_harris_brief(img1)
    kp2_multi, desc2_multi, scales2 = detect_multiscale_harris_brief(img2)

    matches_multi, inliers_multi, H_multi = match_and_estimate_homography(
        kp1_multi, desc1_multi, kp2_multi, desc2_multi
    )

    n_inliers_multi = 0 if inliers_multi is None else int(np.sum(inliers_multi))

    # -----------------------------
    # Affichage console
    # -----------------------------
    print("=== Comparaison mono-échelle vs multi-échelle ===")
    print(f"Mono-échelle :")
    print(f"  Points image 1 : {len(kp1_single)}")
    print(f"  Points image 2 : {len(kp2_single)}")
    print(f"  Matches        : {len(matches_single)}")
    print(f"  Inliers        : {n_inliers_single}")

    print(f"\nMulti-échelle :")
    print(f"  Points image 1 : {len(kp1_multi)}")
    print(f"  Points image 2 : {len(kp2_multi)}")
    print(f"  Matches        : {len(matches_multi)}")
    print(f"  Inliers        : {n_inliers_multi}")

    if len(scales1) > 0:
        print("\nRépartition des échelles (image 1) :")
        for s in np.unique(scales1):
            print(f"  échelle {s}: {(scales1 == s).sum()} points")

    if len(scales2) > 0:
        print("\nRépartition des échelles (image 2) :")
        for s in np.unique(scales2):
            print(f"  échelle {s}: {(scales2 == s).sum()} points")

    # -----------------------------
    # Figure comparaison barres
    # -----------------------------
    labels = ["Points img1", "Points img2", "Matches", "Inliers"]
    single_vals = [len(kp1_single), len(kp2_single), len(matches_single), n_inliers_single]
    multi_vals = [len(kp1_multi), len(kp2_multi), len(matches_multi), n_inliers_multi]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, single_vals, width, label="Mono-échelle")
    ax.bar(x + width / 2, multi_vals, width, label="Multi-échelle")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Comparaison mono-échelle vs multi-échelle")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output, "comparaison_barres.png"), dpi=200)
    plt.close(fig)

    # -----------------------------
    # Visualisation des matchs mono
    # -----------------------------
    fig_single = draw_matches(
        img1, img2,
        kp1_single, kp2_single,
        matches_single,
        inliers=inliers_single,
        max_lines=80
    )
    fig_single.suptitle("Correspondances mono-échelle (inliers RANSAC)")
    fig_single.savefig(os.path.join(args.output, "matches_mono_echelle.png"), dpi=200, bbox_inches="tight")
    plt.close(fig_single)

    # -----------------------------
    # Visualisation des matchs multi
    # -----------------------------
    fig_multi = draw_matches(
        img1, img2,
        kp1_multi, kp2_multi,
        matches_multi,
        inliers=inliers_multi,
        max_lines=80
    )
    fig_multi.suptitle("Correspondances multi-échelles (inliers RANSAC)")
    fig_multi.savefig(os.path.join(args.output, "matches_multi_echelle.png"), dpi=200, bbox_inches="tight")
    plt.close(fig_multi)

    print(f"\nRésultats sauvegardés dans : {args.output}")


if __name__ == "__main__":
    main()