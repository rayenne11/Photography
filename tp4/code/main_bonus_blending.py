import os
import argparse
import numpy as np
from skimage.io import imsave

from Tools.pyramid_blend import pyramid_blend_sequence
from Tools.mosaic import build_automatic_mosaic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Dossier des images")
    parser.add_argument("--output", required=True, help="Dossier de sortie")
    parser.add_argument("--reference", type=int, default=0, help="Index de l'image de référence")
    parser.add_argument("--levels", type=int, default=5, help="Nombre de niveaux de pyramide")
    parser.add_argument("--sigma", type=float, default=1.0, help="Sigma pour les pyramides gaussiennes")
    parser.add_argument("--max_ratio", type=float, default=0.8, help="Seuil Lowe ratio pour SIFT")
    parser.add_argument("--residual_threshold", type=float, default=2.0, help="Seuil RANSAC")
    parser.add_argument("--max_trials", type=int, default=1000, help="Nombre max d'itérations RANSAC")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    result = build_automatic_mosaic(
        input_dir=args.input_dir,
        reference_idx=args.reference,
        blend_mode="average",  
        max_ratio=args.max_ratio,
        residual_threshold=args.residual_threshold,
        max_trials=args.max_trials,
    )

    warped_images = result["warped_images"]
    warped_masks = result["warped_masks"]

    pano_pyramid = pyramid_blend_sequence(
        warped_images,
        warped_masks,
        levels=args.levels,
        sigma=args.sigma
    )

    out_path = os.path.join(args.output, "panorama_pyramid_blend.jpg")
    imsave(out_path, (np.clip(pano_pyramid, 0, 1) * 255).astype(np.uint8))

    mosaic_avg = result["mosaic"]
    out_avg_path = os.path.join(args.output, "panorama_average.jpg")
    imsave(out_avg_path, (np.clip(mosaic_avg, 0, 1) * 255).astype(np.uint8))

    print(f"Panorama blend pyramidal sauvegardé : {out_path}")
    print(f"Panorama blend moyen sauvegardé : {out_avg_path}")


if __name__ == "__main__":
    main()