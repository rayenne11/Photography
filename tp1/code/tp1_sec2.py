#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP1 Section 2: Dématriçage (Demosaicking)

Ce script:
1. Charge les mosaïques TIFF normalisées et les métadonnées depuis ./images_intermediaires_sec1/
2. Applique le dématriçage par interpolation bilinéaire (À IMPLÉMENTER)
3. Applique le dématriçage Malvar-He-Cutler 2004 (À IMPLÉMENTER)
5. Génère des images de comparaison
6. Sauvegarde dans ./images_intermediaires_sec2/

Usage:
    python tp1_sec2.py --input-dir images_intermediaires_sec1 --output-dir images_intermediaires_sec2
"""

import numpy as np
import glob
import os
import time
from scipy.signal import convolve2d

from tp1_io import load_tiff, load_metadata, save_tiff16, save_jpeg, linear_to_srgb
from tp1_rapport import (
    html_document,
    section,
    subsection,
    figure,
    table,
    algorithm_box,
    save_report,
    create_demosaic_comparison_figure,
    create_difference_figure,
    find_edge_region,
    create_demosaic_zoom_figure,
)


# =============================================================================
# Fonctions Utilitaires
# =============================================================================


def get_color_masks(pattern_2x2, H, W):
    """
    Créer des masques booléens pour les canaux R, G, B selon le motif de Bayer.

    Args:
        pattern_2x2: Motif de Bayer 2x2 (ex: [['R','G'],['G','B']])
        H, W: Dimensions de l'image

    Returns:
        masks: Dict avec les masques booléens pour 'R', 'G', 'B'
        positions: Dict avec les positions (i,j) dans le motif 2x2 pour chaque couleur
    """
    positions = {"R": [], "G": [], "B": []}
    for i in range(2):
        for j in range(2):
            positions[pattern_2x2[i][j]].append((i, j))

    masks = {}
    for color in "RGB":
        mask = np.zeros((H, W), dtype=bool)
        for i, j in positions[color]:
            mask[i::2, j::2] = True
        masks[color] = mask

    return masks, positions


# =============================================================================
# Algorithmes de Dématriçage
# =============================================================================


def demosaic_bilinear(raw_data, pattern_2x2):
    """
    Dématriçage par interpolation bilinéaire.

    Approche simple: interpoler les valeurs de couleur manquantes
    en utilisant la moyenne des pixels voisins de la même couleur.

    Args:
        raw_data: Image mosaïque 2D normalisée [0, 1]
        pattern_2x2: Motif de Bayer 2x2 (ex: [['R','G'],['G','B']])

    Returns:
        Image RGB 3D [H, W, 3] normalisée [0, 1]
    """
    H, W = raw_data.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    masks, positions = get_color_masks(pattern_2x2, H, W)

    R = np.zeros((H, W), dtype=np.float32); R[masks["R"]] = raw_data[masks["R"]]
    G = np.zeros((H, W), dtype=np.float32); G[masks["G"]] = raw_data[masks["G"]]
    B = np.zeros((H, W), dtype=np.float32); B[masks["B"]] = raw_data[masks["B"]]

    k_cross = np.array([[0, 1, 0],
                        [1, 0, 1],
                        [0, 1, 0]], dtype=np.float32)
    k_diag = np.array([[1, 0, 1],
                       [0, 0, 0],
                       [1, 0, 1]], dtype=np.float32)

    def interp(channel, mask, kernel):
        num = convolve2d(channel, kernel, mode="same", boundary="symm")
        den = convolve2d(mask.astype(np.float32), kernel, mode="same", boundary="symm")
        den = np.where(den == 0, 1.0, den)
        out = num / den
        out[mask] = channel[mask]
        return out

    G_full = interp(G, masks["G"], k_cross)

    R_full = interp(R, masks["R"], k_diag)  

    R_h = convolve2d(R, np.array([[0, 0, 0],
                                 [1, 0, 1],
                                 [0, 0, 0]], np.float32), mode="same", boundary="symm")
    R_h_den = convolve2d(masks["R"].astype(np.float32), np.array([[0, 0, 0],
                                                                  [1, 0, 1],
                                                                  [0, 0, 0]], np.float32), mode="same", boundary="symm")
    R_h_den = np.where(R_h_den == 0, 1.0, R_h_den)
    R_h = R_h / R_h_den

    R_v = convolve2d(R, np.array([[0, 1, 0],
                                 [0, 0, 0],
                                 [0, 1, 0]], np.float32), mode="same", boundary="symm")
    R_v_den = convolve2d(masks["R"].astype(np.float32), np.array([[0, 1, 0],
                                                                  [0, 0, 0],
                                                                  [0, 1, 0]], np.float32), mode="same", boundary="symm")
    R_v_den = np.where(R_v_den == 0, 1.0, R_v_den)
    R_v = R_v / R_v_den

    # Décider si le pixel G est sur "rangée R" (R à gauche/droite) ou "rangée B" (R en haut/bas)
    for y in range(H):
        for x in range(W):
            if masks["R"][y, x]:
                continue
            if masks["G"][y, x]:
                has_lr = (x - 1 >= 0 and masks["R"][y, x - 1]) or (x + 1 < W and masks["R"][y, x + 1])
                R_full[y, x] = R_h[y, x] if has_lr else R_v[y, x]

    # B manquant (symétrique)
    B_full = interp(B, masks["B"], k_diag)
    B_h = convolve2d(B, np.array([[0, 0, 0],
                                 [1, 0, 1],
                                 [0, 0, 0]], np.float32), mode="same", boundary="symm")
    B_h_den = convolve2d(masks["B"].astype(np.float32), np.array([[0, 0, 0],
                                                                  [1, 0, 1],
                                                                  [0, 0, 0]], np.float32), mode="same", boundary="symm")
    B_h_den = np.where(B_h_den == 0, 1.0, B_h_den)
    B_h = B_h / B_h_den

    B_v = convolve2d(B, np.array([[0, 1, 0],
                                 [0, 0, 0],
                                 [0, 1, 0]], np.float32), mode="same", boundary="symm")
    B_v_den = convolve2d(masks["B"].astype(np.float32), np.array([[0, 1, 0],
                                                                  [0, 0, 0],
                                                                  [0, 1, 0]], np.float32), mode="same", boundary="symm")
    B_v_den = np.where(B_v_den == 0, 1.0, B_v_den)
    B_v = B_v / B_v_den

    for y in range(H):
        for x in range(W):
            if masks["B"][y, x]:
                continue
            if masks["G"][y, x]:
                has_lr = (x - 1 >= 0 and masks["B"][y, x - 1]) or (x + 1 < W and masks["B"][y, x + 1])
                B_full[y, x] = B_h[y, x] if has_lr else B_v[y, x]

    rgb[:, :, 0] = R_full
    rgb[:, :, 1] = G_full
    rgb[:, :, 2] = B_full
    return np.clip(rgb, 0, 1)


def demosaic_malvar(raw_data, pattern_2x2):
    """
    Dématriçage par la méthode Malvar-He-Cutler (2004).

    Interpolation corrigée par gradient qui réduit les artefacts de couleur.
    Référence: "High-Quality Linear Interpolation for Demosaicing of Bayer-Patterned Color Images"

    Args:
        raw_data: Image mosaïque 2D normalisée [0, 1]
        pattern_2x2: Motif de Bayer 2x2 (ex: [['R','G'],['G','B']])

    Returns:
        Image RGB 3D [H, W, 3] normalisée [0, 1]

    TODO: Implémenter l'algorithme Malvar-He-Cutler avec les noyaux 5×5
          décrits dans la Figure 2 de l'article.

    Indices:
    - Les noyaux sont définis pour différentes configurations:
      * G aux positions R/B
      * R aux positions G dans les rangées R
      * R aux positions G dans les rangées B
      * R aux positions B
      * (et symétriquement pour B)
    - Les noyaux utilisent des corrections de gradient pour réduire les artefacts
    """
    H, W = raw_data.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    masks, _ = get_color_masks(pattern_2x2, H, W)

    raw = raw_data.astype(np.float32)

    # Noyaux MHC 
    k_G_at_RB = np.array([
        [0, 0,-1, 0, 0],
        [0, 0, 2, 0, 0],
        [-1,2, 4, 2,-1],
        [0, 0, 2, 0, 0],
        [0, 0,-1, 0, 0],
    ], np.float32) / 8.0

    k_R_at_G_in_Rrow = np.array([
        [0, 0, 0.5, 0, 0],
        [0,-1, 0, -1, 0],
        [-1,4, 5, 4,-1],
        [0,-1, 0, -1, 0],
        [0, 0, 0.5, 0, 0],
    ], np.float32) / 8.0

    k_R_at_G_in_Brow = np.array([
        [0, 0,-1, 0, 0],
        [0,-1, 4, -1, 0],
        [0.5,0, 5, 0,0.5],
        [0,-1, 4, -1, 0],
        [0, 0,-1, 0, 0],
    ], np.float32) / 8.0

    k_R_at_B = np.array([
        [0, 0,-1.5,0, 0],
        [0, 2, 0, 2, 0],
        [-1.5,0, 6, 0,-1.5],
        [0, 2, 0, 2, 0],
        [0, 0,-1.5,0, 0],
    ], np.float32) / 8.0

    k_B_at_R = k_R_at_B
    k_B_at_G_in_Brow = k_R_at_G_in_Rrow
    k_B_at_G_in_Rrow = k_R_at_G_in_Brow
    

    R = np.zeros((H, W), np.float32); R[masks["R"]] = raw[masks["R"]]
    G = np.zeros((H, W), np.float32); G[masks["G"]] = raw[masks["G"]]
    B = np.zeros((H, W), np.float32); B[masks["B"]] = raw[masks["B"]]

    G_est = convolve2d(raw, k_G_at_RB, mode="same", boundary="symm")
    G_full = G.copy()
    G_full[~masks["G"]] = G_est[~masks["G"]]

    # Estimer R
    R_full = R.copy()
    R_at_B = convolve2d(raw, k_R_at_B, mode="same", boundary="symm")
    R_full[masks["B"]] = R_at_B[masks["B"]]

    R_at_G_rrow = convolve2d(raw, k_R_at_G_in_Rrow, mode="same", boundary="symm")
    R_at_G_brow = convolve2d(raw, k_R_at_G_in_Brow, mode="same", boundary="symm")

    for y in range(H):
        for x in range(W):
            if not masks["G"][y, x]:
                continue
            has_R_lr = (x - 1 >= 0 and masks["R"][y, x - 1]) or (x + 1 < W and masks["R"][y, x + 1])
            R_full[y, x] = (R_at_G_rrow if has_R_lr else R_at_G_brow)[y, x]

    # Estimer B (symétrique)
    B_full = B.copy()
    B_at_R = convolve2d(raw, k_B_at_R, mode="same", boundary="symm")
    B_full[masks["R"]] = B_at_R[masks["R"]]

    B_at_G_brow = convolve2d(raw, k_B_at_G_in_Brow, mode="same", boundary="symm")
    B_at_G_rrow = convolve2d(raw, k_B_at_G_in_Rrow, mode="same", boundary="symm")

    for y in range(H):
        for x in range(W):
            if not masks["G"][y, x]:
                continue
            has_B_lr = (x - 1 >= 0 and masks["B"][y, x - 1]) or (x + 1 < W and masks["B"][y, x + 1])
            B_full[y, x] = (B_at_G_brow if has_B_lr else B_at_G_rrow)[y, x]

    rgb[:, :, 0] = R_full
    rgb[:, :, 1] = G_full
    rgb[:, :, 2] = B_full
    return np.clip(rgb, 0, 1)


# =============================================================================
# Métriques de Qualité
# =============================================================================


def compute_psnr(img1, img2):
    """Calculer le PSNR entre deux images."""
    mse = np.mean((img1 - img2) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def compute_ssim(img1, img2):
    """
    Calculer le SSIM simplifié entre deux images.

    Note: Pour une implémentation complète, utilisez skimage.metrics.structural_similarity
    """
    from skimage.metrics import structural_similarity as ssim

    return ssim(img1, img2, data_range=1.0, channel_axis=2 if img1.ndim == 3 else None)


# =============================================================================
# Génération du Rapport HTML
# =============================================================================


def generate_report(results, output_dir):
    """Générer le rapport HTML pour la section 2."""
    # Section des algorithmes
    algorithms = algorithm_box(
        "A) Interpolation Bilinéaire",
        "<p>Moyenne des pixels voisins de la même couleur. Simple mais produit des artefacts aux contours.</p>",
    )
    algorithms += algorithm_box(
        "B) Malvar-He-Cutler (2004)",
        "<p>Interpolation corrigée par gradient. Réduit les artefacts de couleur aux contours. <strong>À IMPLÉMENTER</strong></p>",
    )
    algorithms += algorithm_box(
        "C) Dématriçage Appris",
        "<p>Modèle entraîné sur des fenêtres locales. Pour cycles supérieurs. <strong>À IMPLÉMENTER</strong></p>",
    )

    content = section("Algorithmes implémentés", algorithms, icon="📘")

    for result in results:
        basename = result["basename"]
        metrics = result.get("metrics", {})

        # Tableau des métriques
        rows = [
            [
                "Bilinéaire",
                f"{metrics.get('bilinear', {}).get('time', 0):.3f}",
                "-",
                "-",
            ],
        ]
        if "malvar" in metrics:
            rows.append(
                [
                    "Malvar-He-Cutler",
                    f"{metrics['malvar'].get('time', 0):.3f}",
                    f"{metrics['malvar'].get('psnr_vs_bilinear', 0):.2f}",
                    f"{metrics['malvar'].get('ssim_vs_bilinear', 0):.4f}",
                ]
            )

        section_content = subsection(
            "Comparaison côte à côte",
            figure(
                f"{basename}_comparison.png", "Comparaison des méthodes de dématriçage"
            ),
        )

        section_content += subsection(
            "Métriques de qualité",
            table(
                ["Méthode", "Temps (s)", "PSNR vs Bilinéaire", "SSIM vs Bilinéaire"],
                rows,
            ),
        )

        section_content += subsection(
            "Zoom sur les artefacts",
            figure(
                f"{basename}_zoom.png", "Recadrages montrant les artefacts de contour"
            ),
        )

        content += section(basename, section_content)

    html = html_document(
        "TP1 - Section 2",
        "Dématriçage (Demosaicing)",
        "🎨",
        content,
        accent_color="#778da9",
    )

    save_report(html, os.path.join(output_dir, "rapport_section2.html"))


# =============================================================================
# Traitement Principal
# =============================================================================


def process_mosaic_files(
    input_dir="images_intermediaires_sec1",
    output_dir="images_intermediaires_sec2",
    enable_malvar=True,
    enable_learned=False,
):
    """Traiter tous les fichiers TIFF mosaïques et appliquer le dématriçage."""
    os.makedirs(output_dir, exist_ok=True)

    tiff_files = [
        f
        for f in sorted(glob.glob(os.path.join(input_dir, "*.tiff")))
        if "zoom" not in f
    ]

    if not tiff_files:
        print(f"Aucun fichier TIFF trouvé dans {input_dir}/")
        return

    print(f"\n{'#'*60}")
    print("# Section 2: Dématriçage")
    print(f"{'#'*60}")
    print(f"\n{len(tiff_files)} fichier(s) TIFF trouvé(s)")

    results = []

    for tiff_path in tiff_files:
        basename = os.path.splitext(os.path.basename(tiff_path))[0]
        json_path = os.path.join(input_dir, f"{basename}.json")

        if not os.path.exists(json_path):
            print(f"  Ignoré {basename}: métadonnées non trouvées")
            continue

        print(f"\n{'='*60}")
        print(f"Traitement: {basename}")
        print("=" * 60)

        try:
            raw_data = load_tiff(tiff_path)
            metadata = load_metadata(json_path)
            pattern_2x2 = metadata["bayer_pattern_2x2"]

            result = {"basename": basename, "metrics": {}}

            # Bilinéaire (toujours exécuté)
            print("  [A] Dématriçage bilinéaire...")
            t0 = time.time()
            rgb_bilinear = demosaic_bilinear(raw_data, pattern_2x2)
            t_bilinear = time.time() - t0
            save_tiff16(
                rgb_bilinear, os.path.join(output_dir, f"{basename}_bilinear.tiff")
            )
            save_jpeg(
                rgb_bilinear, os.path.join(output_dir, f"{basename}_bilinear.jpg")
            )
            result["metrics"]["bilinear"] = {"time": t_bilinear}

            # Malvar-He-Cutler
            rgb_malvar = None
            if enable_malvar:
                print("  [B] Dématriçage Malvar-He-Cutler...")
                t0 = time.time()
                rgb_malvar = demosaic_malvar(raw_data, pattern_2x2)
                t_malvar = time.time() - t0
                save_tiff16(
                    rgb_malvar, os.path.join(output_dir, f"{basename}_malvar.tiff")
                )
                save_jpeg(
                    rgb_malvar, os.path.join(output_dir, f"{basename}_malvar.jpg")
                )
                result["metrics"]["malvar"] = {
                    "time": t_malvar,
                    "psnr_vs_bilinear": compute_psnr(rgb_malvar, rgb_bilinear),
                    "ssim_vs_bilinear": compute_ssim(rgb_malvar, rgb_bilinear),
                }

            # Figure de comparaison
            print("  Création des figures de comparaison...")
            images = {"Bilinéaire": rgb_bilinear}
            if rgb_malvar is not None:
                images["Malvar-He-Cutler"] = rgb_malvar

            create_demosaic_comparison_figure(
                images,
                os.path.join(output_dir, f"{basename}_comparison.png"),
                linear_to_srgb,
                title=f"Comparaison - {basename}",
            )

            # Figure de zoom
            edge_pos = find_edge_region(rgb_bilinear)
            center_pos = (rgb_bilinear.shape[0] // 2, rgb_bilinear.shape[1] // 2)
            create_demosaic_zoom_figure(
                images,
                edge_pos,
                center_pos,
                os.path.join(output_dir, f"{basename}_zoom.png"),
                linear_to_srgb,
                title=f"Zoom - {basename}",
            )

            results.append(result)

        except Exception as e:
            print(f"\nErreur lors du traitement de {tiff_path}: {e}")
            import traceback

            traceback.print_exc()

    if results:
        generate_report(results, output_dir)

    print(f"\n{'='*60}")
    print(f"Terminé! {len(results)} image(s) traitée(s) → {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TP1 Section 2: Dématriçage")
    parser.add_argument("--input-dir", "-i", default="images_intermediaires_sec1")
    parser.add_argument("--output-dir", "-o", default="images_intermediaires_sec2")
    parser.add_argument(
        "--no-malvar", action="store_true", help="Désactiver Malvar-He-Cutler"
    )
    parser.add_argument(
        "--learned",
        action="store_true",
        help="Activer le dématriçage appris (cycles supérieurs)",
    )

    args = parser.parse_args()
    process_mosaic_files(
        args.input_dir,
        args.output_dir,
        enable_malvar=not args.no_malvar,
        enable_learned=args.learned,
    )
