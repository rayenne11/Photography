from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from Tools.utils_io import ensure_dir, load_image, save_image
from Tools.warp import appliqueTransformation


H1 = np.array([
    [0.9752, 0.0013, -100.3164],
    [-0.4886, 1.7240, 24.8480],
    [-0.0016, 0.0004, 1.0000],
], dtype=np.float64)

H2 = np.array([
    [0.1814, 0.7402, 34.3412],
    [1.0209, 0.1534, 60.3258],
    [0.0005, 0.0, 1.0000],
], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description='TP4 - Réchauffement panoramas')
    parser.add_argument('--input', required=True, help='Chemin vers pouliot.jpg')
    parser.add_argument('--output', required=True, help='Dossier de sortie')
    parser.add_argument('--preserve_origin', action='store_true', help='Préserver l\'origine de l\'image')
    args = parser.parse_args()

    out_dir = ensure_dir(args.output)
    img = load_image(args.input)

    img_h1, _ = appliqueTransformation(img, H1, preserve_origin=args.preserve_origin)
    img_h2, _ = appliqueTransformation(img, H2, preserve_origin=args.preserve_origin)

    save_image(Path(out_dir) / 'pouliot_H1.jpg', img_h1)
    save_image(Path(out_dir) / 'pouliot_H2.jpg', img_h2)

    print(f'Images sauvegardées dans: {out_dir}')


if __name__ == '__main__':
    main()
