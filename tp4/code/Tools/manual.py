from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np

from .utils_io import save_points_csv


def select_correspondences(img1: np.ndarray, img2: np.ndarray, n_points: int | None = None,
                           title: str = 'Sélection de points') -> tuple[np.ndarray, np.ndarray]:
   
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(img1)
    axes[0].set_title('Image 1')
    axes[1].imshow(img2)
    axes[1].set_title('Image 2')
    for ax in axes:
        ax.axis('off')
    fig.suptitle(title)
    plt.tight_layout()

    print('\nCliquez les points dans l\'image 1, puis appuyez sur Entrée.')
    pts1 = plt.ginput(n=n_points, timeout=0)
    print('Cliquez les points correspondants dans l\'image 2, puis appuyez sur Entrée.')
    pts2 = plt.ginput(n=len(pts1), timeout=0)
    plt.close(fig)

    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)

    if len(pts1) != len(pts2) or len(pts1) < 4:
        raise ValueError('Il faut sélectionner le même nombre de points dans les deux images et au moins 4.')

    return pts1, pts2


def save_pair_points(output_dir: str | Path, idx: int, src_pts: np.ndarray, dst_pts: np.ndarray) -> Tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    src_path = output_dir / f'pair_{idx:02d}_src.csv'
    dst_path = output_dir / f'pair_{idx:02d}_dst.csv'
    save_points_csv(src_path, src_pts)
    save_points_csv(dst_path, dst_pts)
    return src_path, dst_path
