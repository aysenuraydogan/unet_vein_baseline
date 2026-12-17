"""
Photometric perturbations for NIR vein images (torch, GPU friendly).

All functions take x: [B,1,H,W] float in [0,1] and return the same shape.
The same functions are used for (a) random training augmentation and
(b) fixed-severity corruptions in the robustness benchmark, so train and
test perturbations are defined in exactly one place.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _bc(v, x):
    """Broadcast a scalar or per-sample tensor to [B,1,1,1]."""
    if not torch.is_tensor(v):
        v = torch.tensor(float(v), device=x.device, dtype=x.dtype)
    return v.to(x.device, x.dtype).reshape(-1, 1, 1, 1)


def brightness(x, f):
    return (x * _bc(f, x)).clamp(0, 1)


def contrast(x, f):
    m = x.mean(dim=(2, 3), keepdim=True)
    return ((x - m) * _bc(f, x) + m).clamp(0, 1)


def gamma(x, g):
    return x.clamp(1e-6, 1.0) ** _bc(g, x)


def _grid(x):
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype),
        torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    return xx[None, None], yy[None, None]


def illumination_gradient(x, strength, angle):
    """Linear LED fall-off across the image: gain in [1-s, 1]."""
    xx, yy = _grid(x)
    a = _bc(angle, x)
    u = xx * torch.cos(a) + yy * torch.sin(a)          # [-1,1] (approximately)
    u = (u.clamp(-1, 1) + 1) / 2                         # [0,1]
    gain = 1.0 - _bc(strength, x) * u
    return (x * gain).clamp(0, 1)


def vignette(x, strength, cx=0.0, cy=0.0, sigma=0.6):
    """Bright spot (LED hot-spot) with dark periphery: gain in [1-s, 1]."""
    xx, yy = _grid(x)
    r2 = (xx - _bc(cx, x)) ** 2 + (yy - _bc(cy, x)) ** 2
    spot = torch.exp(-r2 / (2 * _bc(sigma, x) ** 2))
    gain = 1.0 - _bc(strength, x) * (1.0 - spot)
    return (x * gain).clamp(0, 1)


def gaussian_noise(x, std):
    n = torch.randn_like(x)
    return (x + n * _bc(std, x)).clamp(0, 1)


def gaussian_blur(x, sigma: float):
    if sigma <= 0:
        return x
    k = int(2 * math.ceil(3 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))
    return x.clamp(0, 1)


def clahe_np(gray_u8: np.ndarray, clip: float, tile: int = 8) -> np.ndarray:
    """CLAHE on a uint8 grayscale image (CPU, OpenCV)."""
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(tile, tile)).apply(gray_u8)


# -----------------------------------------------------------------------------
# Random training augmentation
# -----------------------------------------------------------------------------
def mild_photometric(x):
    """Same mild augmentation as mobileattention.py (brightness/contrast ±10%, p=0.5 each)."""
    b = x.shape[0]
    dev = x.device
    on = (torch.rand(b, device=dev) < 0.5).float()
    f = 1 + on * (torch.rand(b, device=dev) * 0.2 - 0.1)
    x = brightness(x, f)
    on = (torch.rand(b, device=dev) < 0.5).float()
    f = 1 + on * (torch.rand(b, device=dev) * 0.2 - 0.1)
    return contrast(x, f)


def strong_photometric(x, p: float = 0.5, use_blur: bool = False):
    """Randomised illumination/contrast/sensor perturbation (per-sample parameters).

    Ops (each with probability p): brightness [0.45,1.6], contrast [0.45,1.5],
    gamma [0.6,1.7], linear illumination gradient (s<=0.6), LED hot-spot vignette
    (s<=0.55), Gaussian noise (std<=0.06). Blur is OFF by default so that it stays an
    *unseen* corruption in the robustness benchmark.
    """
    b = x.shape[0]
    dev = x.device

    def on():
        return (torch.rand(b, device=dev) < p).float()

    def U(lo, hi):
        return torch.rand(b, device=dev) * (hi - lo) + lo

    m = on(); x = brightness(x, 1 + m * (U(0.45, 1.6) - 1))
    m = on(); x = contrast(x, 1 + m * (U(0.45, 1.5) - 1))
    m = on(); x = gamma(x, 1 + m * (U(0.6, 1.7) - 1))
    m = on(); x = illumination_gradient(x, m * U(0.0, 0.6), U(0, 2 * math.pi))
    m = on(); x = vignette(x, m * U(0.0, 0.55), U(-0.4, 0.4), U(-0.4, 0.4), U(0.4, 0.9))
    m = on(); x = gaussian_noise(x, m * U(0.0, 0.06))
    if use_blur:
        if np.random.rand() < p:
            x = gaussian_blur(x, float(np.random.uniform(0.5, 2.0)))
    return x


# -----------------------------------------------------------------------------
# Fixed-severity corruptions for the robustness benchmark
# -----------------------------------------------------------------------------
# family -> (list of 3 severity parameters, seen_in_strong_aug)
CORRUPTIONS: Dict[str, dict] = {
    "brightness_low":  dict(levels=[0.70, 0.50, 0.35], seen=True),
    "brightness_high": dict(levels=[1.30, 1.60, 2.00], seen=True),
    "contrast_low":    dict(levels=[0.70, 0.50, 0.30], seen=True),
    "gamma_dark":      dict(levels=[1.40, 1.80, 2.20], seen=True),
    "illum_gradient":  dict(levels=[0.30, 0.50, 0.70], seen=True),
    "led_hotspot":     dict(levels=[0.30, 0.50, 0.70], seen=True),
    "gaussian_noise":  dict(levels=[0.02, 0.05, 0.08], seen=True),
    "gaussian_blur":   dict(levels=[1.0, 2.0, 3.0], seen=False),
    # Realistic low-cost device condition: dim + hot-spot + sensor noise.
    "pi_like_combo":   dict(levels=[1, 2, 3], seen=True),
    # Pre-processing shift on the RAW NIR image (needs the raw image):
    # severity 1/2 = CLAHE with a different clip limit, 3 = no CLAHE at all.
    "clahe_shift":     dict(levels=[8.0, 1.0, 0.0], seen=False),
}


def apply_corruption(x, name: str, severity: int, raw=None, seed: int = 0):
    """x: CLAHE input [B,1,H,W]; raw: raw NIR [B,1,H,W] (only for clahe_shift)."""
    lv = CORRUPTIONS[name]["levels"][severity - 1]
    if name == "brightness_low" or name == "brightness_high":
        return brightness(x, lv)
    if name == "contrast_low":
        return contrast(x, lv)
    if name == "gamma_dark":
        return gamma(x, lv)
    if name == "illum_gradient":
        return illumination_gradient(x, lv, 0.0)
    if name == "led_hotspot":
        return vignette(x, lv, 0.0, 0.0, 0.6)
    if name == "gaussian_noise":
        g = torch.Generator(device="cpu").manual_seed(seed)
        n = torch.randn(x.shape, generator=g).to(x.device, x.dtype)
        return (x + n * lv).clamp(0, 1)
    if name == "gaussian_blur":
        return gaussian_blur(x, lv)
    if name == "pi_like_combo":
        s = int(lv)
        y = brightness(x, [0.8, 0.6, 0.45][s - 1])
        y = vignette(y, [0.25, 0.4, 0.55][s - 1], 0.0, 0.0, 0.6)
        g = torch.Generator(device="cpu").manual_seed(seed)
        n = torch.randn(x.shape, generator=g).to(x.device, x.dtype)
        return (y + n * [0.015, 0.03, 0.045][s - 1]).clamp(0, 1)
    if name == "clahe_shift":
        if raw is None:
            raise ValueError("clahe_shift needs the raw NIR image")
        if lv == 0.0:
            return raw
        out = []
        for r in raw:
            u8 = (r[0].detach().cpu().numpy() * 255).round().astype(np.uint8)
            out.append(torch.from_numpy(clahe_np(u8, lv).astype(np.float32) / 255.0)[None])
        return torch.stack(out).to(x.device, x.dtype)
    raise KeyError(name)
