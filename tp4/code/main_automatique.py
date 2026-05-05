from __future__ import annotations

import argparse
from pathlib import Path

from Tools.mosaic import build_automatic_mosaic
from Tools.utils_io import ensure_dir, save_image
from Tools.viz import save_matched_features_plot, save_warped_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description='TP4 - Mosaïque automatique')
    parser.add_argument('--input_dir', required=True, help='Dossier contenant les images d\'une série')
    parser.add_argument('--output', required=True, help='Dossier de sortie')
    parser.add_argument('--reference', type=int, default=0, help='Indice de l\'image de référence')
    parser.add_argument('--blend', default='average', choices=['average', 'max', 'overwrite'], help='Mode de fusion')
    parser.add_argument('--max_ratio', type=float, default=0.8, help='Seuil de ratio test pour SIFT')
    parser.add_argument('--residual_threshold', type=float, default=2.0, help='Seuil RANSAC')
    parser.add_argument('--max_trials', type=int, default=1000, help='Nombre max d\'itérations RANSAC')
    args = parser.parse_args()

    out_dir = ensure_dir(args.output)
    result = build_automatic_mosaic(
        input_dir=args.input_dir,
        reference_idx=args.reference,
        blend_mode=args.blend,
        max_ratio=args.max_ratio,
        residual_threshold=args.residual_threshold,
        max_trials=args.max_trials,
    )

    save_image(Path(out_dir) / 'mosaic_automatic.jpg', result['mosaic'])
    save_warped_sequence(result['warped_images'], Path(out_dir) / 'warped_images', prefix='auto')

    for k, pair in enumerate(result['pair_data']):
        save_matched_features_plot(
            result['images'][pair['dst_index']],
            result['images'][pair['src_index']],
            pair['kp_ref'],
            pair['kp_other'],
            pair['matches'],
            pair['inliers'],
            Path(out_dir) / f'matches_pair_{k:02d}.jpg',
            only_inliers=True,
            title=f'Appariements SIFT + RANSAC {pair["src_index"]} -> {pair["dst_index"]}',
        )

    print(f'Mosaïque automatique sauvegardée dans: {out_dir}')


if __name__ == '__main__':
    main()
