import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from pyramid_blend import (
    to_float01, multires_blend, vertical_mask,
)
from style_transfer_portrait import style_transfer_portrait


def save_image(path, im):
    im = np.clip(im, 0.0, 1.0)
    imageio.imwrite(path, (im * 255).astype(np.uint8))


def normalize_vis(im):
    im = im.astype(np.float64)
    im = im - im.min()
    return im / (im.max() + 1e-12)


def save_illustration(out_path, imA, imB, mask, GA_LA, GB_LB, GM, Lblend, blended, max_levels_show=4):
    GA, LA = GA_LA
    GB, LB = GB_LB

    levels = len(GM)
    show_m = min(max_levels_show, levels)

    fig = plt.figure(figsize=(18, 10))

    ax = fig.add_subplot(3, 4, 1); ax.imshow(imA); ax.set_title("Image A"); ax.axis("off")
    ax = fig.add_subplot(3, 4, 2); ax.imshow(imB); ax.set_title("Image B"); ax.axis("off")
    ax = fig.add_subplot(3, 4, 3); ax.imshow(mask, cmap="gray"); ax.set_title("Masque"); ax.axis("off")
    ax = fig.add_subplot(3, 4, 4); ax.imshow(blended); ax.set_title("Résultat"); ax.axis("off")

    for i in range(show_m):
        ax = fig.add_subplot(3, 4, 5 + i)
        mk = GM[i]
        if mk.ndim == 3:
            mk = mk[..., 0]
        ax.imshow(mk, cmap="gray")
        ax.set_title(f"Mask G{i}")
        ax.axis("off")

    for j in range(show_m, 4):
        ax = fig.add_subplot(3, 4, 5 + j)
        ax.axis("off")

    k = 2 if len(LA) > 2 else 0

    ax = fig.add_subplot(3, 4, 9)
    ax.imshow(normalize_vis(LA[k]) if LA[k].ndim == 2 else np.clip(normalize_vis(LA[k]), 0, 1))
    ax.set_title(f"LA[{k}]"); ax.axis("off")

    ax = fig.add_subplot(3, 4, 10)
    ax.imshow(normalize_vis(LB[k]) if LB[k].ndim == 2 else np.clip(normalize_vis(LB[k]), 0, 1))
    ax.set_title(f"LB[{k}]"); ax.axis("off")

    ax = fig.add_subplot(3, 4, 11)
    ax.imshow(normalize_vis(Lblend[k]) if Lblend[k].ndim == 2 else np.clip(normalize_vis(Lblend[k]), 0, 1))
    ax.set_title(f"Lblend[{k}]"); ax.axis("off")

    ax = fig.add_subplot(3, 4, 12)
    low = Lblend[-1]
    ax.imshow(np.clip(low, 0, 1))
    ax.set_title("Low (last level)"); ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def save_figure10_like(out_path, imA, imB, mask, LA, LB, GM, Lblend, blended, max_levels=None):

    def norm(im):
        im = im.astype(np.float64)
        im = im - im.min()
        return im / (im.max() + 1e-12)

    mask2 = mask[..., 0] if mask.ndim == 3 else mask

    levels = len(GM)
    if max_levels is not None:
        levels = min(levels, max_levels)

    fig = plt.figure(figsize=(16, 3 * (1 + levels)))

    ax = fig.add_subplot(1 + levels, 4, 1); ax.imshow(imA); ax.set_title("Image A"); ax.axis("off")
    ax = fig.add_subplot(1 + levels, 4, 2); ax.imshow(imB); ax.set_title("Image B"); ax.axis("off")
    ax = fig.add_subplot(1 + levels, 4, 3); ax.imshow(mask2, cmap="gray"); ax.set_title("Masque"); ax.axis("off")
    ax = fig.add_subplot(1 + levels, 4, 4); ax.imshow(blended); ax.set_title("Résultat"); ax.axis("off")

    for k in range(levels):
        # GM[k]
        mk = GM[k]
        if mk.ndim == 3:
            mk = mk[..., 0]
        ax = fig.add_subplot(1 + levels, 4, 4 * (k + 1) + 1)
        ax.imshow(mk, cmap="gray")
        ax.set_title(f"GM[{k}]")
        ax.axis("off")

        # LA[k]
        ax = fig.add_subplot(1 + levels, 4, 4 * (k + 1) + 2)
        if LA[k].ndim == 2:
            ax.imshow(norm(LA[k]), cmap="gray")
        else:
            ax.imshow(np.clip(norm(LA[k]), 0, 1))
        ax.set_title(f"LA[{k}]")
        ax.axis("off")

        # LB[k]
        ax = fig.add_subplot(1 + levels, 4, 4 * (k + 1) + 3)
        if LB[k].ndim == 2:
            ax.imshow(norm(LB[k]), cmap="gray")
        else:
            ax.imshow(np.clip(norm(LB[k]), 0, 1))
        ax.set_title(f"LB[{k}]")
        ax.axis("off")

        # Lblend[k]
        ax = fig.add_subplot(1 + levels, 4, 4 * (k + 1) + 4)
        if Lblend[k].ndim == 2:
            ax.imshow(norm(Lblend[k]), cmap="gray")
        else:
            ax.imshow(np.clip(norm(Lblend[k]), 0, 1))
        ax.set_title(f"Lblend[{k}]")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="TP2 Partie 3 - Mélange multirésolution + (crédit) style transfer")
    parser.add_argument("--out", default="results_part3", help="Dossier de sortie")
    parser.add_argument("--levels", type=int, default=6, help="Niveaux de pyramides")
    parser.add_argument("--sigma", type=float, default=1.0, help="Sigma blur par niveau (pyramide)")

    # (1) Pommange
    parser.add_argument("--apple", help="Image pomme")
    parser.add_argument("--orange", help="Image orange")

    # (2) Masque irrégulier (images + mask)
    parser.add_argument("--imgA", help="Image A (masque irrégulier)")
    parser.add_argument("--imgB", help="Image B (masque irrégulier)")
    parser.add_argument("--mask", help="Masque irrégulier (blanc=A, noir=B)")

    # (3) propre photo
    parser.add_argument("--myA", help="photo A")
    parser.add_argument("--myB", help="photo B")
    parser.add_argument("--myMask", help="Ton masque (blanc=A, noir=B)")

    # Figure détaillée pour un résultat précis
    parser.add_argument("--illustrate", choices=["pommange", "irregular", "my"], default="irregular",
                        help="Quel résultat illustrer en détail (figure 10-like)")

    # Crédit style transfer
    parser.add_argument("--style_content", help="Portrait content")
    parser.add_argument("--style_exemplar", help="Portrait style (exemple)")
    parser.add_argument("--style_strength", type=float, default=1.0, help="Force style (0..1)")
    parser.add_argument("--style_levels", type=int, default=5, help="Niveaux stack style transfer")
    parser.add_argument("--style_sigma0", type=float, default=2.0, help="Sigma0 stack style transfer")

    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results = {}

    # -----------------------
    # 1) Pommange
    # -----------------------
    if args.apple and args.orange:
        apple = to_float01(imageio.imread(args.apple))
        orange = to_float01(imageio.imread(args.orange))

        h = min(apple.shape[0], orange.shape[0])
        w = min(apple.shape[1], orange.shape[1])
        apple = apple[:h, :w]
        orange = orange[:h, :w]
        m = vertical_mask((h, w), split=0.5, left_is_A=True)

        blended, GA_LA, GB_LB, GM, Lblend = multires_blend(
            apple, orange, m, levels=args.levels, sigma=args.sigma
        )
        GA, LA = GA_LA
        GB, LB = GB_LB
        save_figure10_like(
          "results_part3/figure10_like.png",
          apple, orange, m, LA, LB, GM, Lblend, blended
        )


        out_img = os.path.join(args.out, "pommange.png")
        save_image(out_img, blended)
        results["pommange"] = (apple, orange, m, GA_LA, GB_LB, GM, Lblend, blended)
        print("[OK] Pommange:", out_img)

    # -----------------------
    # 2) Masque irrégulier
    # -----------------------
    if args.imgA and args.imgB and args.mask:
        A = to_float01(imageio.imread(args.imgA))
        B = to_float01(imageio.imread(args.imgB))
        M = to_float01(imageio.imread(args.mask))

        blended, GA_LA, GB_LB, GM, Lblend = multires_blend(
            A, B, M, levels=args.levels, sigma=args.sigma
        )
        GA, LA = GA_LA
        GB, LB = GB_LB
        save_figure10_like(
          "results_part3/figure10_like.png",
          A, B, M, LA, LB, GM, Lblend, blended
        )

        out_img = os.path.join(args.out, "blend_irregular.png")
        save_image(out_img, blended)
        results["irregular"] = (A, B, M, GA_LA, GB_LB, GM, Lblend, blended)
        print("[OK] Blend irrégulier:", out_img)

        save_image(os.path.join(args.out, "irregular_A.png"), A)
        save_image(os.path.join(args.out, "irregular_B.png"), B)
        if M.ndim == 3:
            save_image(os.path.join(args.out, "irregular_mask.png"), M[..., :3])
        else:
            save_image(os.path.join(args.out, "irregular_mask.png"), np.clip(M, 0, 1))

    # -----------------------
    # 3) Mes propres photos
    # -----------------------
    if args.myA and args.myB and args.myMask:
        A = to_float01(imageio.imread(args.myA))
        B = to_float01(imageio.imread(args.myB))
        M = to_float01(imageio.imread(args.myMask))

        blended, GA_LA, GB_LB, GM, Lblend = multires_blend(
            A, B, M, levels=args.levels, sigma=args.sigma
        )
        GA, LA = GA_LA
        GB, LB = GB_LB
        save_figure10_like(
          "results_part3/figure10_like.png",
          A, B, M, LA, LB, GM, Lblend, blended
        )

        out_img = os.path.join(args.out, "blend_myphotos.png")
        save_image(out_img, blended)
        results["my"] = (A, B, M, GA_LA, GB_LB, GM, Lblend, blended)
        print("[OK] Blend tes photos:", out_img)

        save_image(os.path.join(args.out, "my_A.png"), A)
        save_image(os.path.join(args.out, "my_B.png"), B)
        if M.ndim == 3:
            save_image(os.path.join(args.out, "my_mask.png"), M[..., :3])
        else:
            save_image(os.path.join(args.out, "my_mask.png"), np.clip(M, 0, 1))

    # -----------------------
    # Illustration détaillée
    # -----------------------
    if args.illustrate in results:
        imA, imB, mask, GA_LA, GB_LB, GM, Lblend, blended = results[args.illustrate]
        ill_path = os.path.join(args.out, f"illustration_{args.illustrate}.png")
        mask_disp = mask.mean(axis=-1) if mask.ndim == 3 else mask
        save_illustration(ill_path, imA, imB, mask_disp, GA_LA, GB_LB, GM, Lblend, blended)
        print("[OK] Illustration détaillée:", ill_path)

    # -----------------------
    # Crédit: style transfer portraits
    # -----------------------
    if args.style_content and args.style_exemplar:
        content = to_float01(imageio.imread(args.style_content))
        style = to_float01(imageio.imread(args.style_exemplar))

        out = style_transfer_portrait(
            content, style,
            levels=args.style_levels,
            sigma0=args.style_sigma0,
            strength=args.style_strength
        )

        out_img = os.path.join(args.out, "style_transfer_portrait.png")
        save_image(out_img, out)
        print("[OK] Style transfer (crédit):", out_img)


if __name__ == "__main__":
    main()
