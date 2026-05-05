from typing import Tuple

import cv2
import numpy as np

from .config import OperatorConfig


def resize_image(img: np.ndarray, size_hw: Tuple[int, int], interpolation: int) -> np.ndarray:
    h, w = size_hw
    out = cv2.resize(img, (w, h), interpolation=interpolation)
    if out.ndim == 2:
        out = out[..., None]
    return out


def compute_lr_size(h: int, w: int, scale: int) -> Tuple[int, int]:
    return max(1, h // scale), max(1, w // scale)


def gaussian_blur_rgb(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img.copy()
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)


def unsharp_mask(img: np.ndarray, sigma: float = 1.2, amount: float = 1.5) -> np.ndarray:
    blur = gaussian_blur_rgb(img, sigma)
    sharp = img + amount * (img - blur)
    return np.clip(sharp, 0.0, 1.0)


def psf2otf(psf: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    pad = np.zeros(shape, dtype=np.float32)
    kh, kw = psf.shape
    pad[:kh, :kw] = psf
    pad = np.roll(pad, -(kh // 2), axis=0)
    pad = np.roll(pad, -(kw // 2), axis=1)
    otf = np.fft.fft2(pad)
    return otf


def l0_smoothing_single_channel(
    img: np.ndarray,
    lam: float = 0.02,
    kappa: float = 2.0,
    beta_max: float = 1e5
) -> np.ndarray:
    h, w = img.shape

    fx = np.array([[1, -1]], dtype=np.float32)
    fy = np.array([[1], [-1]], dtype=np.float32)

    otf_fx = psf2otf(fx, (h, w))
    otf_fy = psf2otf(fy, (h, w))
    denorm = np.abs(otf_fx) ** 2 + np.abs(otf_fy) ** 2

    S = img.astype(np.float32).copy()
    FI = np.fft.fft2(S)

    beta = 2.0 * lam

    while beta < beta_max:
        h_diff = np.roll(S, -1, axis=1) - S
        v_diff = np.roll(S, -1, axis=0) - S

        mask = (h_diff ** 2 + v_diff ** 2) < (lam / beta)
        h_diff[mask] = 0.0
        v_diff[mask] = 0.0

        div = (np.roll(h_diff, 1, axis=1) - h_diff) + (np.roll(v_diff, 1, axis=0) - v_diff)

        FS = (FI + beta * np.fft.fft2(div)) / (1.0 + beta * denorm)
        S = np.real(np.fft.ifft2(FS)).astype(np.float32)

        beta *= kappa

    return np.clip(S, 0.0, 1.0)


def l0_smoothing_rgb(img: np.ndarray, lam: float = 0.02, kappa: float = 2.0, beta_max: float = 1e5) -> np.ndarray:
    channels = [l0_smoothing_single_channel(img[..., c], lam=lam, kappa=kappa, beta_max=beta_max) for c in range(img.shape[2])]
    return np.stack(channels, axis=-1)


def apply_operator(img: np.ndarray, cfg: OperatorConfig) -> np.ndarray:
    mode = cfg.mode.lower()
    if mode == "unsharp":
        return unsharp_mask(img, sigma=cfg.unsharp_sigma, amount=cfg.unsharp_amount)
    if mode == "l0":
        return l0_smoothing_rgb(img, lam=cfg.l0_lambda, kappa=cfg.l0_kappa, beta_max=cfg.l0_beta_max)
    raise ValueError(f"Unsupported operator mode: {cfg.mode}")
