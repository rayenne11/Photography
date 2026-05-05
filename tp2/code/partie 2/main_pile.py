import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from piles import to_float01, to_gray, laplacian_stack
from pyramides import laplacian_pyramid, pyramid_levels_as_original


def normalize_for_vis(im):
    im = im.astype(np.float64)
    im = im - im.min()
    return im / (im.max() + 1e-12)


def save_grid(images, titles, out_path, cmap=None, ncols=5, figsize=(16, 6)):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=figsize)

    for i, (im, title) in enumerate(zip(images, titles), start=1):
        ax = fig.add_subplot(nrows, ncols, i)
        if im.ndim == 2:
            ax.imshow(im, cmap=cmap if cmap else "gray")
        else:
            ax.imshow(np.clip(im, 0, 1))
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def make_stack_figs(im, levels, sigma0, out_prefix):
    G, L, sigmas = laplacian_stack(im, levels=levels, sigma0=sigma0)

    # Visu Laplacien (sauf dernier qui est low freq)
    L_vis = []
    for k in range(levels):
        if k < levels - 1:
            if L[k].ndim == 2:
                L_vis.append(normalize_for_vis(L[k]))
            else:
                tmp = np.zeros_like(L[k])
                for c in range(L[k].shape[-1]):
                    tmp[..., c] = normalize_for_vis(L[k][..., c])
                L_vis.append(tmp)
        else:
            L_vis.append(np.clip(L[k], 0, 1))

    save_grid(G, [f"G{k} (σ={sigmas[k]:.1f})" for k in range(levels)],
              out_prefix + "_pile_gaussienne.png", ncols=levels, figsize=(3*levels, 3))

    save_grid(L_vis, [f"L{k}" if k < levels-1 else f"Low (G{levels-1})" for k in range(levels)],
              out_prefix + "_pile_laplacienne.png", ncols=levels, figsize=(3*levels, 3))


def make_pyramid_figs(im, levels, sigma, out_prefix):
    Gp, Lp = laplacian_pyramid(im, levels=levels, sigma=sigma)
    is_color = (im.ndim == 3)
    H, W = im.shape[:2]

    # Pour affichage à taille originale
    G_up = pyramid_levels_as_original(Gp, (H, W), is_color=is_color)
    L_up = pyramid_levels_as_original(Lp, (H, W), is_color=is_color)

    L_vis = []
    for k in range(levels):
        if k < levels - 1:
            if L_up[k].ndim == 2:
                L_vis.append(normalize_for_vis(L_up[k]))
            else:
                tmp = np.zeros_like(L_up[k])
                for c in range(L_up[k].shape[-1]):
                    tmp[..., c] = normalize_for_vis(L_up[k][..., c])
                L_vis.append(tmp)
        else:
            L_vis.append(np.clip(L_up[k], 0, 1))

    save_grid(G_up, [f"G{k} (pyr, upsampled)" for k in range(levels)],
              out_prefix + "_pyramide_gaussienne_upsampled.png", ncols=levels, figsize=(3*levels, 3))

    save_grid(L_vis, [f"L{k} (pyr)" if k < levels-1 else f"Low (G{levels-1})" for k in range(levels)],
              out_prefix + "_pyramide_laplacienne_upsampled.png", ncols=levels, figsize=(3*levels, 3))


def main():
    parser = argparse.ArgumentParser(description="TP2 Partie 2 - Piles + (crédit) Pyramides")
    parser.add_argument("--dali", required=True, help="Chemin image Dali 'Lincoln & Gala'")
    parser.add_argument("--hybrid", required=True, help="Chemin de ton image hybride préférée (résultat partie 1)")
    parser.add_argument("--out", default="results_part2", help="Dossier de sortie")
    parser.add_argument("--levels", type=int, default=5, help="Nombre de niveaux")
    parser.add_argument("--sigma0", type=float, default=2.0, help="Sigma initial pour la pile (2,4,8,...)")
    parser.add_argument("--pyr_sigma", type=float, default=1.0, help="Sigma de blur à chaque niveau de la pyramide")
    parser.add_argument("--mode", choices=["gray", "color"], default="gray", help="Traiter en gris ou couleur")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    dali = to_float01(imageio.imread(args.dali))
    hyb = to_float01(imageio.imread(args.hybrid))

    if args.mode == "gray":
        dali = to_gray(dali)
        hyb = to_gray(hyb)

    # --- DALI: piles + pyramides ---
    prefix_dali = os.path.join(args.out, f"dali_{args.mode}_L{args.levels}")
    make_stack_figs(dali, levels=args.levels, sigma0=args.sigma0, out_prefix=prefix_dali)
    make_pyramid_figs(dali, levels=args.levels, sigma=args.pyr_sigma, out_prefix=prefix_dali)

    # --- HYBRID: piles + pyramides ---
    prefix_hyb = os.path.join(args.out, f"hybrid_{args.mode}_L{args.levels}")
    make_stack_figs(hyb, levels=args.levels, sigma0=args.sigma0, out_prefix=prefix_hyb)
    make_pyramid_figs(hyb, levels=args.levels, sigma=args.pyr_sigma, out_prefix=prefix_hyb)

    print("[OK] Sauvegardé dans:", args.out)
    print(" -", prefix_dali + "_pile_gaussienne.png")
    print(" -", prefix_dali + "_pile_laplacienne.png")
    print(" -", prefix_dali + "_pyramide_gaussienne_upsampled.png")
    print(" -", prefix_dali + "_pyramide_laplacienne_upsampled.png")
    print(" -", prefix_hyb + "_pile_gaussienne.png")
    print(" -", prefix_hyb + "_pile_laplacienne.png")
    print(" -", prefix_hyb + "_pyramide_gaussienne_upsampled.png")
    print(" -", prefix_hyb + "_pyramide_laplacienne_upsampled.png")


if __name__ == "__main__":
    main()
