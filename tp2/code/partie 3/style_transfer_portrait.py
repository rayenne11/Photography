import numpy as np
from skimage.filters import gaussian
from skimage.color import rgb2lab, lab2rgb


def to_float01(im: np.ndarray) -> np.ndarray:
    im = im.astype(np.float64)
    if im.max() > 1.0:
        im = im / 255.0
    if im.ndim == 3 and im.shape[-1] == 4:
        im = im[..., :3]
    return np.clip(im, 0.0, 1.0)


def laplacian_stack_from_original(im, levels=5, sigma0=2.0):
    im = to_float01(im)
    channel_axis = -1 if im.ndim == 3 else None

    sigmas = [sigma0 * (2 ** k) for k in range(levels)]
    G = [gaussian(im, sigma=s, channel_axis=channel_axis) for s in sigmas]

    L = []
    for k in range(levels - 1):
        L.append(G[k] - G[k + 1])
    L.append(G[-1])
    return G, L, sigmas


def match_detail_energy(content_band, style_band, eps=1e-6):
    if content_band.ndim == 2:
        sc = content_band.std()
        ss = style_band.std()
        return content_band * (ss / (sc + eps))
    else:
        out = np.zeros_like(content_band)
        for c in range(content_band.shape[-1]):
            sc = content_band[..., c].std()
            ss = style_band[..., c].std()
            out[..., c] = content_band[..., c] * (ss / (sc + eps))
        return out


def global_color_transfer_lab(content_rgb, style_rgb, eps=1e-6):
    c = rgb2lab(to_float01(content_rgb))
    s = rgb2lab(to_float01(style_rgb))

    out = np.zeros_like(c)
    for ch in range(3):
        mc, sc = c[..., ch].mean(), c[..., ch].std()
        ms, ss = s[..., ch].mean(), s[..., ch].std()
        out[..., ch] = (c[..., ch] - mc) * (ss / (sc + eps)) + ms

    out_rgb = lab2rgb(out)
    return np.clip(out_rgb, 0.0, 1.0)


def style_transfer_portrait(content_rgb, style_rgb, levels=5, sigma0=2.0, strength=1.0):
    content_rgb = to_float01(content_rgb)
    style_rgb = to_float01(style_rgb)

    # 1) transfert couleur global
    content_col = global_color_transfer_lab(content_rgb, style_rgb)

    # 2) stacks
    _, Lc, _ = laplacian_stack_from_original(content_col, levels=levels, sigma0=sigma0)
    _, Ls, _ = laplacian_stack_from_original(style_rgb, levels=levels, sigma0=sigma0)

    # 3) match détails sur les niveaux sauf le dernier (low freq)
    Lout = []
    for k in range(levels - 1):
        matched = match_detail_energy(Lc[k], Ls[k])
        Lout.append((1.0 - strength) * Lc[k] + strength * matched)

    Lout.append(Lc[-1])

    # 4) reconstruction : somme des bandes
    out = np.zeros_like(content_rgb)
    for band in Lout:
        out += band
    return np.clip(out, 0.0, 1.0)
