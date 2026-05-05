import numpy as np
from skimage.transform import resize
from skimage.filters import gaussian


def ensure_float01(img):
    img = img.astype(np.float64)
    if img.max() > 1.0:
        img /= 255.0
    return np.clip(img, 0.0, 1.0)


def ensure_3c(img):
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    return img


def gaussian_pyramid(img, levels=5, sigma=1.0):
    pyr = [img]
    current = img
    for _ in range(levels - 1):
        blurred = gaussian(current, sigma=sigma, channel_axis=-1, preserve_range=True)
        h, w = blurred.shape[:2]
        down = resize(
            blurred,
            (max(1, h // 2), max(1, w // 2)),
            anti_aliasing=True,
            preserve_range=True
        )
        pyr.append(down)
        current = down
    return pyr


def laplacian_pyramid(img, levels=5, sigma=1.0):
    g_pyr = gaussian_pyramid(img, levels=levels, sigma=sigma)
    l_pyr = []

    for i in range(len(g_pyr) - 1):
        current = g_pyr[i]
        next_img = g_pyr[i + 1]
        up = resize(
            next_img,
            current.shape,
            anti_aliasing=True,
            preserve_range=True
        )
        l_pyr.append(current - up)

    l_pyr.append(g_pyr[-1])
    return l_pyr


def reconstruct_from_laplacian(l_pyr):
    current = l_pyr[-1]
    for i in range(len(l_pyr) - 2, -1, -1):
        current = resize(
            current,
            l_pyr[i].shape,
            anti_aliasing=True,
            preserve_range=True
        ) + l_pyr[i]
    return np.clip(current, 0.0, 1.0)


def build_soft_overlap_mask(mask_a, mask_b, blur_sigma=15.0):
    overlap = (mask_a > 0) & (mask_b > 0)

    if not np.any(overlap):
        # aucun chevauchement
        out = (mask_a > 0).astype(np.float64)
        return out

    ys, xs = np.where(overlap)
    x_min, x_max = xs.min(), xs.max()

    h, w = mask_a.shape
    blend = np.zeros((h, w), dtype=np.float64)

    blend[(mask_a > 0) & (mask_b == 0)] = 1.0

    if x_max == x_min:
        blend[overlap] = 0.5
    else:
        x_coords = np.arange(w, dtype=np.float64)
        alpha = 1.0 - (x_coords - x_min) / (x_max - x_min)
        alpha = np.clip(alpha, 0.0, 1.0)
        blend[overlap] = alpha[xs]

    blend = gaussian(blend, sigma=blur_sigma, preserve_range=True)
    return np.clip(blend, 0.0, 1.0)


def pyramid_blend_two_images(img_a, img_b, mask_a, mask_b, levels=5, sigma=1.0):
    
    img_a = ensure_3c(ensure_float01(img_a))
    img_b = ensure_3c(ensure_float01(img_b))

    if mask_a.ndim == 3:
        mask_a = mask_a[..., 0]
    if mask_b.ndim == 3:
        mask_b = mask_b[..., 0]

    blend_mask = build_soft_overlap_mask(mask_a, mask_b)
    blend_mask_3 = np.repeat(blend_mask[..., None], 3, axis=2)

    lap_a = laplacian_pyramid(img_a, levels=levels, sigma=sigma)
    lap_b = laplacian_pyramid(img_b, levels=levels, sigma=sigma)
    g_mask = gaussian_pyramid(blend_mask_3, levels=levels, sigma=sigma)

    blended_pyr = []
    for la, lb, gm in zip(lap_a, lap_b, g_mask):
        blended = gm * la + (1.0 - gm) * lb
        blended_pyr.append(blended)

    result = reconstruct_from_laplacian(blended_pyr)

    final_mask = ((mask_a > 0) | (mask_b > 0)).astype(np.float64)
    result *= final_mask[..., None]

    return np.clip(result, 0.0, 1.0)


def pyramid_blend_sequence(images, masks, levels=5, sigma=1.0):
    
    assert len(images) == len(masks)
    result = images[0]
    result_mask = masks[0]

    for i in range(1, len(images)):
        result = pyramid_blend_two_images(
            result, images[i], result_mask, masks[i], levels=levels, sigma=sigma
        )
        result_mask = ((result_mask > 0) | (masks[i] > 0)).astype(np.float64)

    return np.clip(result, 0.0, 1.0)