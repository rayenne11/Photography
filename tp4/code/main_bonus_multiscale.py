import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread

from Tools.multiscale_features import detect_multiscale_harris_brief


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    img = imread(args.image)
    kps, desc, scales = detect_multiscale_harris_brief(img)

    print(f"Nombre de points détectés : {len(kps)}")
    if len(scales) > 0:
        unique_scales = np.unique(scales)
        for s in unique_scales:
            print(f"  échelle {s}: {(scales == s).sum()} points")

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(img)
    
    if len(kps) > 0:
        unique_scales = np.unique(scales)
    
        # couleurs fixes pour chaque échelle 
        colors = ['red', 'blue', 'lime', 'yellow', 'cyan']
    
        for i, s in enumerate(unique_scales):
            pts = kps[scales == s]
            color = colors[i % len(colors)]
    
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=10,
                c=color,
                label=f"Scale {s}"
            )
    
    
        ax.legend(loc='upper right')
    
    ax.set_title("Points caractéristiques multi-échelles")
    ax.axis("off")

    out_path = os.path.join(args.output, "multiscale_features.png")
    plt.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    
    print(f"Visualisation sauvegardée : {out_path}")


if __name__ == "__main__":
    main()