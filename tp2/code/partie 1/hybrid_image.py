import numpy as np
from skimage.filters import gaussian


def hybrid_image(im1, im2, cutoff_low, cutoff_high):
    """
      - im1 -> composante basses fréquences (Gaussian low-pass)
      - im2 -> composante hautes fréquences (im2 - Gaussian(im2))

    """
    im1 = im1.astype(np.float64)
    im2 = im2.astype(np.float64)

    if im1.max() > 1.0:
        im1 = im1 / 255.0
    if im2.max() > 1.0:
        im2 = im2 / 255.0

    # Low-pass sur im1
    low = gaussian(im1, sigma=cutoff_low)

    # High-pass sur im2
    im2_blur = gaussian(im2, sigma=cutoff_high)
    high = im2 - im2_blur

    # Hybrid 
    hybrid = low + high
    hybrid = np.clip(hybrid, 0.0, 1.0)

    return hybrid, low, high
