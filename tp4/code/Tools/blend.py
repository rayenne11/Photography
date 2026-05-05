from __future__ import annotations

import numpy as np


def blend_pair(base: np.ndarray, base_mask: np.ndarray, new: np.ndarray, new_mask: np.ndarray,
               mode: str = 'average') -> tuple[np.ndarray, np.ndarray]:
    base = base.copy()
    base_mask = base_mask.copy().astype(bool)
    new_mask = new_mask.astype(bool)

    only_new = new_mask & ~base_mask
    overlap = new_mask & base_mask

    if base.ndim == 2:
        base = base[..., None]
    if new.ndim == 2:
        new = new[..., None]

    base[only_new] = new[only_new]

    if np.any(overlap):
        if mode == 'overwrite':
            base[overlap] = new[overlap]
        elif mode == 'max':
            base[overlap] = np.maximum(base[overlap], new[overlap])
        elif mode == 'average':
            base[overlap] = 0.5 * base[overlap] + 0.5 * new[overlap]
        else:
            raise ValueError(f"Mode de fusion inconnu: {mode}")

    out_mask = base_mask | new_mask
    if base.shape[-1] == 1:
        base = base[..., 0]
    return base, out_mask.astype(np.float64)


def blend_sequence(warped_images: list[np.ndarray], masks: list[np.ndarray], mode: str = 'average') -> np.ndarray:
    mosaic = warped_images[0].copy()
    mask = masks[0].copy()
    for img, m in zip(warped_images[1:], masks[1:]):
        mosaic, mask = blend_pair(mosaic, mask, img, m, mode=mode)
    return mosaic
