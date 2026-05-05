import numpy as np
import matplotlib.pyplot as plt
from skimage.filters import gaussian


def stacks(im, n, sigma0=2.0, show=True, save_path=None, title="Gaussian & Laplacian stacks"):
    im = im.astype(np.float64)
    if im.max() > 1.0:
        im = im / 255.0

    sigmas = [sigma0 * (2 ** k) for k in range(n)]
    gauss_stack = [gaussian(im, sigma=s) for s in sigmas]

    lap_stack = []
    for k in range(n - 1):
        lap_stack.append(gauss_stack[k] - gauss_stack[k + 1])
    lap_stack.append(gauss_stack[-1])  

    if not show and save_path is None:
        return gauss_stack, lap_stack

    fig = plt.figure(figsize=(3 * n, 6))
    for i in range(n):
        ax = fig.add_subplot(2, n, i + 1)
        ax.imshow(gauss_stack[i], cmap="gray")
        ax.set_title(f"G{i} (σ={sigmas[i]:.1f})")
        ax.axis("off")

        ax = fig.add_subplot(2, n, n + i + 1)
        # pour voir le Laplacien: on recentre pour affichage
        lap_vis = lap_stack[i]
        if i < n - 1:
            lap_vis = (lap_vis - lap_vis.min()) / (lap_vis.max() - lap_vis.min() + 1e-12)
        ax.imshow(lap_vis, cmap="gray")
        ax.set_title("L" + str(i) if i < n - 1 else f"Low (G{n-1})")
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)

    return gauss_stack, lap_stack
