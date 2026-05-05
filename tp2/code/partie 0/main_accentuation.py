import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from skimage import io, img_as_float
from skimage.filters import gaussian


def unsharp_mask(image: np.ndarray, sigma: float = 1.5, amount: float = 1.0, threshold: float = 0.0) -> np.ndarray:
    
    blurred = gaussian(image, sigma=sigma, channel_axis=-1 if image.ndim == 3 else None)
    detail = image - blurred

    if threshold > 0:
        mask = np.abs(detail) >= threshold
        detail = detail * mask

    sharpened = image + amount * detail
    return np.clip(sharpened, 0.0, 1.0)


def save_comparison_figure(orig: np.ndarray, sharp: np.ndarray, title: str, out_path: str) -> None:
    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    ax1.set_title("Original")
    ax1.axis("off")
    ax1.imshow(orig, cmap="gray" if orig.ndim == 2 else None)

    ax2.set_title("Sharpened (unsharp mask)")
    ax2.axis("off")
    ax2.imshow(sharp, cmap="gray" if sharp.ndim == 2 else None)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def process_one_image(img_path: str, out_dir: str, sigma: float, amount: float, threshold: float) -> None:
    img_name = os.path.splitext(os.path.basename(img_path))[0]

    image = io.imread(img_path)
    image = img_as_float(image)

    # Si image RGBA -> RGB
    if image.ndim == 3 and image.shape[-1] == 4:
        image = image[..., :3]

    sharpened = unsharp_mask(image, sigma=sigma, amount=amount, threshold=threshold)

    os.makedirs(out_dir, exist_ok=True)
    out_img = os.path.join(out_dir, f"{img_name}_sharpened_sigma{sigma}_amount{amount}.png")
    out_fig = os.path.join(out_dir, f"{img_name}_comparison.png")

    io.imsave(out_img, (sharpened * 255).astype(np.uint8))
    save_comparison_figure(image, sharpened, f"{img_name} | sigma={sigma}, amount={amount}, threshold={threshold}", out_fig)

    print(f"[OK] {img_path}")
    print(f"     -> sharpened:  {out_img}")
    print(f"     -> comparison: {out_fig}")


def main():
    parser = argparse.ArgumentParser(description="TP2 Partie 0 - Unsharp masking sur 2 images")
    parser.add_argument("--img1", required=True, help="Chemin vers la 1ère image")
    parser.add_argument("--img2", required=True, help="Chemin vers la 2ème image")
    parser.add_argument("--out", default="results_part0", help="Dossier de sortie")
    parser.add_argument("--sigma", type=float, default=1.5, help="Sigma du flou gaussien (typique: 1.0 à 3.0)")
    parser.add_argument("--amount", type=float, default=1.2, help="Force d'accentuation (typique: 0.8 à 2.0)")
    parser.add_argument("--threshold", type=float, default=0.0, help="Seuil sur |detail| (0 = désactivé)")
    args = parser.parse_args()

    process_one_image(args.img1, args.out, args.sigma, args.amount, args.threshold)
    process_one_image(args.img2, args.out, args.sigma, args.amount, args.threshold)

    print("\nTerminé.")


if __name__ == "__main__":
    main()
