import numpy as np
from skimage.filters import gaussian
from skimage.transform import resize
from skimage.color import rgb2gray


def to_float01(im: np.ndarray) -> np.ndarray:
    im = im.astype(np.float64)
    if im.max() > 1.0:
        im = im / 255.0
    if im.ndim == 3 and im.shape[-1] == 4:
        im = im[..., :3]
    return im


def to_gray(im: np.ndarray) -> np.ndarray:
    im = to_float01(im)
    if im.ndim == 2:
        return im
    return rgb2gray(im)


def downsample2(im: np.ndarray) -> np.ndarray:
    return im[::2, ::2] if im.ndim == 2 else im[::2, ::2, :]


def upsample_to(im: np.ndarray, target_shape_hw, is_color: bool) -> np.ndarray:
    if not is_color:
        return resize(im, target_shape_hw, order=1, mode="reflect", anti_aliasing=False, preserve_range=True)
    else:
        h, w = target_shape_hw
        return resize(im, (h, w, im.shape[-1]), order=1, mode="reflect", anti_aliasing=False, preserve_range=True)


def gaussian_pyramid(im: np.ndarray, levels: int, sigma: float = 1.0):
    im = to_float01(im)
    is_color = (im.ndim == 3)
    channel_axis = -1 if is_color else None

    G = [im]
    for _ in range(levels - 1):
        blurred = gaussian(G[-1], sigma=sigma, channel_axis=channel_axis)
        G.append(downsample2(blurred))
    return G


def laplacian_pyramid(im: np.ndarray, levels: int, sigma: float = 1.0):
    G = gaussian_pyramid(im, levels=levels, sigma=sigma)
    is_color = (G[0].ndim == 3)

    L = []
    for k in range(levels - 1):
        target_shape = G[k].shape[:2]
        up = upsample_to(G[k + 1], target_shape, is_color=is_color)
        L.append(G[k] - up)
    L.append(G[-1])
    return G, L


def pyramid_levels_as_original(G_or_L, original_shape, is_color: bool):
    out = []
    for level_im in G_or_L:
        out.append(upsample_to(level_im, original_shape, is_color=is_color))
    return out
