from __future__ import annotations

import argparse
from pathlib import Path

from Tools.mosaic import build_manual_mosaic
from Tools.utils_io import ensure_dir, save_image
from Tools.viz import save_correspondence_plot, save_warped_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description='TP4 - Mosaïque manuelle')
    parser.add_argument('--input_dir', required=True, help='Dossier contenant les images d\'une série')
    parser.add_argument('--output', required=True, help='Dossier de sortie')
    parser.add_argument('--reference', type=int, default=0, help='Indice de l\'image de référence')
    parser.add_argument('--blend', default='average', choices=['average', 'max', 'overwrite'], help='Mode de fusion')
    parser.add_argument('--interactive', action='store_true', help='Sélection manuelle interactive des points')
    parser.add_argument('--points_dir', default=None, help='Dossier des fichiers de points. Par défaut: input_dir')
    args = parser.parse_args()

    out_dir = ensure_dir(args.output)
    result = build_manual_mosaic(
        input_dir=args.input_dir,
        reference_idx=args.reference,
        blend_mode=args.blend,
        interactive=args.interactive,
        points_dir=args.points_dir,
    )

    save_image(Path(out_dir) / 'mosaic_manual.jpg', result['mosaic'])
    save_warped_sequence(result['warped_images'], Path(out_dir) / 'warped_images', prefix='manual')

    for k, pair in enumerate(result['pair_data']):
        save_correspondence_plot(
            result['images'][pair['src_index']],
            result['images'][pair['dst_index']],
            pair['src_pts'],
            pair['dst_pts'],
            Path(out_dir) / f'correspondences_pair_{k:02d}.jpg',
            title=(
                f'Correspondances manuelles {pair["src_index"]} -> {pair["dst_index"]}\n'
                f'{Path(pair["src_points_file"]).name} / {Path(pair["dst_points_file"]).name}'
            ),
        )

    print(f'Mosaïque manuelle sauvegardée dans: {out_dir}')


if __name__ == '__main__':
    main()
