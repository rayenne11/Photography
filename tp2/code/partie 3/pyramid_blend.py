import numpy as np
from skimage.filters import gaussian
from skimage.transform import resize


def to_float01(im: np.ndarray) -> np.ndarray:
    im = im.astype(np.float64)
    if im.max() > 1.0:
        im = im / 255.0
    if im.ndim == 3 and im.shape[-1] == 4:  # RGBA -> RGB
        im = im[..., :3]
    return np.clip(im, 0.0, 1.0)


def ensure_same_shape(a: np.ndarray, b: np.ndarray):
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    h = min(ha, hb)
    w = min(wa, wb)
    if a.ndim == 2:
        a2 = a[:h, :w]
    else:
        a2 = a[:h, :w, :]
    if b.ndim == 2:
        b2 = b[:h, :w]
    else:
        b2 = b[:h, :w, :]
    return a2, b2


def downsample2(im: np.ndarray) -> np.ndarray:
    return im[::2, ::2] if im.ndim == 2 else im[::2, ::2, :]


def upsample_to(im: np.ndarray, target_hw, is_color: bool) -> np.ndarray:
    h, w = target_hw
    if not is_color:
        return resize(im, (h, w), order=1, mode="reflect", anti_aliasing=False, preserve_range=True)
    else:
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
        target_hw = G[k].shape[:2]
        up = upsample_to(G[k + 1], target_hw, is_color=is_color)
        L.append(G[k] - up)
    L.append(G[-1])
    return G, L


def reconstruct_from_laplacian(L):
    levels = len(L)
    current = L[-1]
    is_color = (current.ndim == 3)

    for k in range(levels - 2, -1, -1):
        target_hw = L[k].shape[:2]
        up = upsample_to(current, target_hw, is_color=is_color)
        current = up + L[k]

    return np.clip(current, 0.0, 1.0)


def prepare_mask(mask: np.ndarray, target_shape_hw, is_color: bool):
    mask = to_float01(mask)
    if mask.ndim == 3:  # RGB -> gray via moyenne 
        mask = mask.mean(axis=-1)

    mask = resize(mask, target_shape_hw, order=1, mode="reflect", anti_aliasing=False, preserve_range=True)
    mask = np.clip(mask, 0.0, 1.0)
    mask = (mask >= 0.5).astype(np.float64)
    if is_color:
        mask = mask[..., None]  # broadcast sur 3 canaux
    return mask


def multires_blend(imA, imB, mask, levels=6, sigma=1.0):
    imA = to_float01(imA)
    imB = to_float01(imB)
    imA, imB = ensure_same_shape(imA, imB)

    is_color = (imA.ndim == 3)
    mask = prepare_mask(mask, imA.shape[:2], is_color=is_color)

    GA, LA = laplacian_pyramid(imA, levels=levels, sigma=sigma)
    GB, LB = laplacian_pyramid(imB, levels=levels, sigma=sigma)

    GM = gaussian_pyramid(mask, levels=levels, sigma=sigma)

    Lblend = []
    for k in range(levels):
        mk = GM[k]
        if is_color and mk.ndim == 2:
            mk = mk[..., None]
        Lblend.append(mk * LA[k] + (1.0 - mk) * LB[k])

    blended = reconstruct_from_laplacian(Lblend)
    return blended, (GA, LA), (GB, LB), GM, Lblend


def vertical_mask(shape_hw, split=0.5, left_is_A=True):
    h, w = shape_hw
    x_split = int(w * split)
    m = np.zeros((h, w), dtype=np.float64)
    if left_is_A:
        m[:, :x_split] = 1.0
    else:
        m[:, x_split:] = 1.0
    return m
