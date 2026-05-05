"""
TP1 Section 5: Réduction du bruit (Noise Reduction)

Appliquée juste après le dématriçage (RGB linéaire).

Méthodes:
A) Filtre gaussien (simple)
B) Filtre bilatéral (préserve les contours)

Usage:
python tp1_sec5.py --input-dir images_intermediaires_sec2 --output-dir images_intermediaires_sec5
"""

import numpy as np
import glob
import os
from scipy.ndimage import gaussian_filter
from skimage.restoration import denoise_bilateral

from tp1_io import load_tiff, save_tiff16, save_jpeg


# Conversion RGB (linéaire) <-> YCbCr (linéaire)

def rgb_to_ycbcr_linear(rgb):
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    # Luminance 
    y = 0.299 * r + 0.587 * g + 0.114 * b

    # Chrominance centrée autour de 0
    cb = (b - y) * 0.564
    cr = (r - y) * 0.713

    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb_linear(ycbcr):
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]

    r = y + cr / 0.713
    b = y + cb / 0.564
    g = (y - 0.299 * r - 0.114 * b) / 0.587

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


# Algorithmes de réduction du bruit

def denoise_gaussian(image, sigma_y=0.35, sigma_c=0.90):
    ycbcr = rgb_to_ycbcr_linear(image)

    y = ycbcr[..., 0]
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]

    y_d = gaussian_filter(y, sigma=sigma_y)
    cb_d = gaussian_filter(cb, sigma=sigma_c)
    cr_d = gaussian_filter(cr, sigma=sigma_c)

    out = np.stack([y_d, cb_d, cr_d], axis=-1)
    return ycbcr_to_rgb_linear(out)


def denoise_bilateral_filter(image, sigma_color_y=0.02, sigma_spatial_y=2, sigma_c=0.80):
    ycbcr = rgb_to_ycbcr_linear(image)

    y = ycbcr[..., 0]
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]

    # Bilatéral sur la luminance 
    y_d = denoise_bilateral(
        y,
        sigma_color=sigma_color_y,
        sigma_spatial=sigma_spatial_y,
        channel_axis=None
    )

    # Lissage doux de la chroma
    cb_d = gaussian_filter(cb, sigma=sigma_c)
    cr_d = gaussian_filter(cr, sigma=sigma_c)

    out = np.stack([y_d, cb_d, cr_d], axis=-1)
    return ycbcr_to_rgb_linear(out)




# Traitement principal

def process_noise_reduction(
    input_dir="images_intermediaires_sec2",
    output_dir="images_intermediaires_sec5",
    suffix="_malvar.tiff",   # recommandé
):
    os.makedirs(output_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(input_dir, f"*{suffix}")))
    if not files:
        print("Aucune image trouvée.")
        return

    results = []

    for path in files:
        basename = os.path.basename(path).replace(suffix, "")
        print(f"\nTraitement bruit: {basename}")

        img = load_tiff(path)  

        # A) Gaussien 
        img_gauss = denoise_gaussian(img, sigma_y=0.35, sigma_c=0.90)

        # B) Bilatéral 
        img_bilat = denoise_bilateral_filter(
            img,
            sigma_color_y=0.02,   
            sigma_spatial_y=2,    
            sigma_c=0.80
        )

        save_tiff16(img_gauss, os.path.join(output_dir, f"{basename}_gaussian.tiff"))
        save_tiff16(img_bilat, os.path.join(output_dir, f"{basename}_bilateral.tiff"))

        save_jpeg(img_gauss, os.path.join(output_dir, f"{basename}_gaussian.jpg"))
        save_jpeg(img_bilat, os.path.join(output_dir, f"{basename}_bilateral.jpg"))

        comparison = np.concatenate([img, img_gauss, img_bilat], axis=1)
        save_jpeg(comparison, os.path.join(output_dir, f"{basename}_comparison.png"))

        results.append({"basename": basename})



if __name__ == "__main__":
    process_noise_reduction()
