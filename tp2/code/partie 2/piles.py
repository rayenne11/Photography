import numpy as np
from skimage.filters import gaussian
from skimage.color import rgb2gray


def to_float01(im: np.ndarray) -> np.ndarray:
    im = im.astype(np.float64)
    if im.max() > 1.0:
        im = im / 255.0
    if im.ndim == 3 and im.shape[-1] == 4:  # RGBA -> RGB
        im = im[..., :3]
    return im


def to_gray(im: np.ndarray) -> np.ndarray:
    im = to_float01(im)
    if im.ndim == 2:
        return im
    return rgb2gray(im)


def gaussian_stack(im: np.ndarray, levels: int, sigma0: float = 2.0):
    im = to_float01(im)
    sigmas = [sigma0 * (2 ** k) for k in range(levels)]

    channel_axis = -1 if im.ndim == 3 else None
    G = [gaussian(im, sigma=s, channel_axis=channel_axis) for s in sigmas]
    return G, sigmas


def laplacian_stack(im: np.ndarray, levels: int, sigma0: float = 2.0):
    G, sigmas = gaussian_stack(im, levels=levels, sigma0=sigma0)
    L = []
    for k in range(levels - 1):
        L.append(G[k] - G[k + 1])
    L.append(G[-1])  # résiduel basse fréquence
    return G, L, sigmas
