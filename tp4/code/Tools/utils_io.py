from __future__ import annotations

from pathlib import Path
from typing import List

import imageio.v2 as imageio
import numpy as np
import os
from skimage import img_as_float


IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
POINT_EXTS = {'.csv', '.txt'}


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_image(path: str | Path) -> np.ndarray:
    img = imageio.imread(path)
    img = img_as_float(img)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]
    return img


def save_image(path: str | Path, img: np.ndarray) -> None:
    arr = np.clip(img, 0.0, 1.0)
    imageio.imwrite(path, (arr * 255).astype(np.uint8))


def list_images(folder: str | Path) -> List[Path]:
    folder = Path(folder)
    files = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


def load_points(path):  
    ext = os.path.splitext(path)[1].lower()

    try:
        pts = np.loadtxt(path, dtype=np.float64, delimiter=',')
    except ValueError:
        pts = np.loadtxt(path, dtype=np.float64)

    pts = np.atleast_2d(pts)

    if pts.shape[1] != 2:
        raise ValueError(
            f"Le fichier {path} doit contenir exactement 2 colonnes (x, y). "
            f"Shape trouvée : {pts.shape}"
        )

    return pts


def save_points_csv(path: str | Path, pts: np.ndarray) -> None:
    np.savetxt(path, pts, fmt='%.8f', delimiter=',')
