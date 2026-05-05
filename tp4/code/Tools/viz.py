from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import plot_matched_features

from .utils_io import ensure_dir


def save_correspondence_plot(img1: np.ndarray, img2: np.ndarray,
                             pts1: np.ndarray, pts2: np.ndarray,
                             out_path: str | Path,
                             title: str = 'Correspondances manuelles') -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(img1)
    axes[0].scatter(pts1[:, 0], pts1[:, 1], s=30)
    axes[0].set_title('Image source')
    axes[0].axis('off')

    axes[1].imshow(img2)
    axes[1].scatter(pts2[:, 0], pts2[:, 1], s=30)
    axes[1].set_title('Image destination')
    axes[1].axis('off')

    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_matched_features_plot(img_ref: np.ndarray, img_other: np.ndarray,
                               kp_ref: np.ndarray, kp_other: np.ndarray,
                               matches: np.ndarray, inliers: np.ndarray,
                               out_path: str | Path,
                               only_inliers: bool = True,
                               title: str = 'Appariements automatiques') -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)

    if only_inliers:
        matches_to_plot = matches[inliers]
    else:
        matches_to_plot = matches

    fig, ax = plt.subplots(figsize=(14, 7))
    plot_matched_features(
        img_ref,
        img_other,
        keypoints0=kp_ref,
        keypoints1=kp_other,
        matches=matches_to_plot,
        ax=ax,
        alignment='horizontal',
    )
    ax.set_title(title)
    ax.axis('off')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_warped_sequence(warped_images: list[np.ndarray], out_dir: str | Path, prefix: str = 'warped') -> None:
    out_dir = Path(out_dir)
    ensure_dir(out_dir)

    from .utils_io import save_image
    for i, img in enumerate(warped_images):
        save_image(out_dir / f'{prefix}_{i:02d}.jpg', img)
