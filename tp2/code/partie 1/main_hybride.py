import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from imageio import imread
from skimage import img_as_float
from skimage.io import imsave
from skimage.color import rgb2gray

from align_images import align_images
from crop_image import crop_image
from hybrid_image import hybrid_image

from skimage.transform import SimilarityTransform, warp


def to_float(im):
    im = img_as_float(im)
    if im.ndim == 3 and im.shape[-1] == 4:
        im = im[..., :3]
    return im


def to_gray(im):
    im = to_float(im)
    if im.ndim == 2:
        return im
    return rgb2gray(im)


def fft_log_amp(im):
    g = to_gray(im)
    F = np.fft.fft2(g)
    Fshift = np.fft.fftshift(F)
    return np.log(np.abs(Fshift) + 1e-8)


def save_image(path, im):
    im = np.clip(im, 0.0, 1.0)
    if im.ndim == 2:
        out = (im * 255).astype(np.uint8)
    else:
        out = (im * 255).astype(np.uint8)
    imsave(path, out)


def normalize_for_vis(im):
    im = im.astype(np.float64)
    im = im - im.min()
    return im / (im.max() + 1e-12)


def plot_freq_analysis(im1, im2, low, high_vis, hybrid, out_path):
    imgs = [im1, im2, low, high_vis, hybrid]
    names = ["Original 1", "Original 2", "Low-pass (im1)", "High-pass (im2)", "Hybrid"]
    spectra = [fft_log_amp(x) for x in imgs]

    fig = plt.figure(figsize=(14, 7))

    # Ligne 1: images
    for i, (im, name) in enumerate(zip(imgs, names), start=1):
        ax = fig.add_subplot(2, 5, i)
        if im.ndim == 2:
            ax.imshow(im, cmap="gray")
        else:
            ax.imshow(im)
        ax.set_title(name)
        ax.axis("off")

    # Ligne 2: spectres (gray)
    for i, (sp, name) in enumerate(zip(spectra, names), start=1):
        ax = fig.add_subplot(2, 5, 5 + i)
        ax.imshow(sp, cmap="gray")
        ax.set_title("FFT log amp\n" + name)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def pick_two_points(img, title="Pick 2 points"):
    plt.figure()
    plt.imshow(img, cmap="gray")
    plt.title(title + " (click 2 points, then press Enter)")
    plt.axis("off")
    pts = plt.ginput(2, timeout=0)
    plt.close()
    if len(pts) != 2:
        raise RuntimeError("Tu dois cliquer exactement 2 points.")
    return np.array(pts, dtype=np.float64)


def align_color_via_gray(im1_color, im2_color):
    g1 = to_gray(im1_color)
    g2 = to_gray(im2_color)

    pts1 = pick_two_points(g1, "Image 1 (reference)")
    pts2 = pick_two_points(g2, "Image 2 (to align)")

    tform = SimilarityTransform()
    tform.estimate(pts2, pts1)

    out_shape = im1_color.shape[:2]
    im2_aligned = warp(im2_color, inverse_map=tform.inverse, output_shape=out_shape, preserve_range=True)

    im1_out = im1_color[:out_shape[0], :out_shape[1], ...] if im1_color.ndim == 3 else im1_color[:out_shape[0], :out_shape[1]]

    im2_aligned = np.clip(im2_aligned, 0.0, 1.0)
    return im1_out, im2_aligned


def main():
    parser = argparse.ArgumentParser(description="TP2 Partie 1 - Images hybrides (gray / color / mixed) + FFT")
    parser.add_argument("--im1", default="./Marilyn_Monroe.png", help="Image 1 (basses fréquences)")
    parser.add_argument("--im2", default="./Albert_Einstein.png", help="Image 2 (hautes fréquences)")
    parser.add_argument("--cutoff_low", type=float, default=7.0, help="sigma gaussien low-pass (pixels)")
    parser.add_argument("--cutoff_high", type=float, default=3.0, help="sigma gaussien pour high-pass (pixels)")
    parser.add_argument("--out", default="results_part1", help="Dossier de sortie")
    parser.add_argument("--align", action="store_true", help="Activer alignement interactif (2 points par image)")
    parser.add_argument("--crop", action="store_true", help="Activer crop interactif après hybride")

    parser.add_argument(
        "--mode",
        choices=["gray", "color", "mixed"],
        default="gray",
        help="gray: tout en gris | color: tout en couleur | mixed: low en couleur + high en gris (recommandé)"
    )

    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    im1_raw = to_float(imread(args.im1))
    im2_raw = to_float(imread(args.im2))

    if args.mode == "gray":
        im1 = to_gray(im1_raw)
        im2 = to_gray(im2_raw)

    elif args.mode == "color":
        if im1_raw.ndim == 2:
            im1 = np.stack([im1_raw] * 3, axis=-1)
        else:
            im1 = im1_raw
        if im2_raw.ndim == 2:
            im2 = np.stack([im2_raw] * 3, axis=-1)
        else:
            im2 = im2_raw

    else:  
        if im1_raw.ndim == 2:
            im1 = np.stack([im1_raw] * 3, axis=-1)
        else:
            im1 = im1_raw
        im2 = to_gray(im2_raw)  

    if args.align:
        if args.mode == "color":
            im1, im2 = align_color_via_gray(im1, im2)
    
        else:
            im1a, im2a = align_images(im1, im2)
    
            im1 = to_float(im1a)
            im2 = to_float(im2a)
    
            if args.mode == "mixed":
                im2 = to_gray(im2)
    
            if args.mode == "gray":
                im1 = to_gray(im1)
                im2 = to_gray(im2)


    hybrid, low, high = hybrid_image(im1, im2, args.cutoff_low, args.cutoff_high)

    if args.crop:
        hybrid = crop_image(hybrid)

    if high.ndim == 2:
        high_vis = normalize_for_vis(high)
    else:
        high_vis = np.zeros_like(high)
        for c in range(high.shape[-1]):
            high_vis[..., c] = normalize_for_vis(high[..., c])

    # Sauvegardes
    base = os.path.join(args.out, f"hybrid_{args.mode}_low{args.cutoff_low}_high{args.cutoff_high}")

    save_image(base + "_im1.png", im1)
    save_image(base + "_im2.png", im2)
    save_image(base + "_low.png", low)
    save_image(base + "_high_vis.png", high_vis)
    save_image(base + "_hybrid.png", hybrid)

    plot_freq_analysis(im1, im2, low, high_vis, hybrid, base + "_freq_analysis.png")

    print("[OK] Mode:", args.mode)
    print("[OK] Résultats sauvegardés dans:", args.out)
    print(" -", base + "_hybrid.png")
    print(" -", base + "_freq_analysis.png")


if __name__ == "__main__":
    main()
