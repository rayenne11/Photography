"""
TP1 Bonus: Filmic (global) + Contrast-stretch

- Filmic global: compression de la dynamique via une courbe filmique (type Hable/Uncharted 2).
- Contrast-stretch: étirement du contraste via percentiles.

Usage (exemples):
python tp1_secBonus.py --input-dir images_intermediaires_sec5 --output-dir images_intermediaires_bonus --suffix _bilateral.tiff
python tp1_secBonus.py --input-dir images_intermediaires_sec4 --output-dir images_intermediaires_bonus --suffix _linear.tiff
"""

import os
import glob
import argparse
import numpy as np

from tp1_io import load_tiff, save_tiff16, save_jpeg, linear_to_srgb


# =============================================================================
# 1) Filmic global (courbe Hable / Uncharted 2)
# =============================================================================

def _uncharted2_tonemap(x: np.ndarray) -> np.ndarray:
    # Hable curve
    A = 0.15
    B = 0.50
    C = 0.10
    D = 0.20
    E = 0.02
    F = 0.30
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F

def tonemap_filmic_rgb(img_lin: np.ndarray, exposure: float = 1.0, white_point: float = 11.2) -> np.ndarray:
    """
    img_lin: RGB linéaire dans [0,1] (ou proche), float.
    exposure: multiplie la luminance (ex: 1.0, 1.2, 0.8)
    white_point: point blanc de la courbe (classique ~11.2)
    """
    x = np.clip(img_lin, 0, None) * exposure

    # Courbe filmique sur chaque canal (global)
    y = _uncharted2_tonemap(x)

    # Normalisation par le point blanc
    w = _uncharted2_tonemap(np.array(white_point, dtype=np.float32))
    y = y / w

    return np.clip(y, 0, 1)

# =============================================================================
# 2) Contrast-stretch (percentiles)
# =============================================================================

def contrast_stretch(img: np.ndarray, low_p: float = 0.5, high_p: float = 99.5, per_channel: bool = True) -> np.ndarray:
    """
    Étire le contraste en remappant [p_low, p_high] -> [0,1]
    """
    x = np.clip(img, 0, 1)

    if per_channel:
        out = np.empty_like(x)
        for c in range(3):
            lo = np.percentile(x[:, :, c], low_p)
            hi = np.percentile(x[:, :, c], high_p)
            if hi <= lo + 1e-8:
                out[:, :, c] = x[:, :, c]
            else:
                out[:, :, c] = (x[:, :, c] - lo) / (hi - lo)
        return np.clip(out, 0, 1)

    # sinon, sur luminance globale
    lo = np.percentile(x, low_p)
    hi = np.percentile(x, high_p)
    if hi <= lo + 1e-8:
        return x
    return np.clip((x - lo) / (hi - lo), 0, 1)


# Main

def process_bonus(input_dir, output_dir, suffix):
    os.makedirs(output_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(input_dir, f"*{suffix}")))
    if not files:
        print("Aucune image trouvée.")
        return

    results = []

    for path in files:
        basename = os.path.basename(path).replace(suffix, "")
        print(f"\n[Bonus] Traitement: {basename}")

        img_lin = load_tiff(path)          
        img_lin = np.clip(img_lin, 0, 1)

        # "Original" encodé sRGB pour comparaison
        img_original_srgb = linear_to_srgb(img_lin)

        # A) Filmic
        img_filmic_lin = tonemap_filmic_rgb(img_lin, exposure=1.0, white_point=11.2)
        img_filmic_srgb = linear_to_srgb(img_filmic_lin)

        # B) Contrast-stretch (sur linéaire puis sRGB)
        img_cs_lin = contrast_stretch(img_lin, low_p=0.5, high_p=99.5, per_channel=True)
        img_cs_srgb = linear_to_srgb(img_cs_lin)

        save_tiff16(img_filmic_lin, os.path.join(output_dir, f"{basename}_filmic.tiff"))
        save_tiff16(img_cs_lin,     os.path.join(output_dir, f"{basename}_contrast_stretch.tiff"))

        save_jpeg(img_original_srgb, os.path.join(output_dir, f"{basename}_original.jpg"))
        save_jpeg(img_filmic_srgb,   os.path.join(output_dir, f"{basename}_filmic.jpg"))
        save_jpeg(img_cs_srgb,       os.path.join(output_dir, f"{basename}_contrast_stretch.jpg"))

        # Comparaison 
        comp = np.concatenate([img_original_srgb, img_filmic_srgb, img_cs_srgb], axis=1)
        save_jpeg(comp, os.path.join(output_dir, f"{basename}_bonus_comparison.png"))

        results.append({"basename": basename})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="images_intermediaires_sec5")
    parser.add_argument("--output-dir", default="images_intermediaires_bonus")
    parser.add_argument("--suffix", default="_bilateral.tiff")
    args = parser.parse_args()

    process_bonus(args.input_dir, args.output_dir, args.suffix)
