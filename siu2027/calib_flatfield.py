"""
Device calibration from person-free flat-field captures (no human images, no ethics approval needed).

Each capture folder is one output of the device's acquisition program
(gray_full.png = 1280x720 grayscale before CLAHE, clahe4_512.png = model input, settings.json).

  python calib_flatfield.py --flat captures_flat/ [--dark captures_dark/] --out calib_out/

--flat : >= 15 folders, a matte white/grey sheet at the normal arm distance, LEDs on,
         camera NOT moved, exposure/gain fixed (auto-exposure off if possible)
--dark : optional >= 10 folders, lens covered, LEDs off, same exposure/gain

Outputs calib_summary.json + calib_figure.png:
  * illumination field over the model's input crop: centre-to-edge fall-off, left/right gradient
    -> comparable to the benchmark's `led_hotspot` / `illum_gradient` strengths (0.3/0.5/0.7)
  * temporal noise vs signal (Poisson-Gauss fit var = a*mean + b) on gray_full
  * temporal noise std in the CLAHE domain (what the model actually sees)
    -> comparable to the benchmark's `gaussian_noise` sigma (0.02/0.05/0.08)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_stack(folder: Path, name: str):
    dirs = sorted(d for d in folder.iterdir() if (d / name).exists())
    if not dirs:
        raise SystemExit(f"no {name} under {folder}")
    arr = np.stack([cv2.imread(str(d / name), cv2.IMREAD_GRAYSCALE).astype(np.float64) / 255 for d in dirs])
    settings = json.loads((dirs[0] / "settings.json").read_text()) if (dirs[0] / "settings.json").exists() else {}
    return arr, settings, len(dirs)


def poisson_gauss_fit(mean, var, nbins=30):
    m, v = mean.ravel(), var.ravel()
    edges = np.quantile(m, np.linspace(0.02, 0.98, nbins + 1))
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (m >= lo) & (m < hi)
        if sel.sum() > 200:
            xs.append(np.median(m[sel])); ys.append(np.median(v[sel]))
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) < 3:
        return dict(a=None, b=None, points=0), xs, ys
    a, b = np.polyfit(xs, ys, 1)
    return dict(a=float(a), b=float(b), points=int(len(xs))), xs, ys


def illumination(mean_img, crop):
    x, y, w, h = crop if crop else (0, 0, mean_img.shape[1], mean_img.shape[0])
    roi = mean_img[y:y + h, x:x + w]
    sm = cv2.GaussianBlur(roi, (0, 0), sigmaX=max(roi.shape) / 30)
    peak = sm.max()
    n = sm / peak
    hh, ww = n.shape
    c = n[hh // 3: 2 * hh // 3, ww // 3: 2 * ww // 3].mean()
    edge = np.concatenate([n[: hh // 10].ravel(), n[-hh // 10:].ravel(), n[:, : ww // 10].ravel(), n[:, -ww // 10:].ravel()]).mean()
    left, right = n[:, : ww // 10].mean(), n[:, -ww // 10:].mean()
    top, bottom = n[: hh // 10].mean(), n[-hh // 10:].mean()
    yy, xx = np.unravel_index(np.argmax(sm), sm.shape)
    return dict(
        peak_position_frac=[float(xx / ww), float(yy / hh)],
        min_over_max=float(n.min()),
        hotspot_strength=float(1 - n.min()),          # compare with led_hotspot 0.3/0.5/0.7
        centre_to_edge_ratio=float(edge / c),
        lr_gradient=float(abs(left - right) / max(left, right)),   # compare with illum_gradient 0.3/0.5/0.7
        tb_gradient=float(abs(top - bottom) / max(top, bottom)),
        mean_level=float(roi.mean()),
    ), n


def nearest(value, levels):
    return int(np.argmin([abs(value - l) for l in levels])) + 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--flat", type=Path, required=True)
    p.add_argument("--dark", type=Path)
    p.add_argument("--out", type=Path, default=Path("calib_out"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    g, settings, n = load_stack(a.flat, "gray_full.png")
    crop = settings.get("crop_xywh")
    mean, var = g.mean(0), g.var(0, ddof=1)
    fit, xs, ys = poisson_gauss_fit(mean, var)
    illum, nmap = illumination(mean, crop)

    res = dict(n_flat_frames=n, camera=settings.get("camera_metadata", {}), crop_xywh=crop,
               clahe=dict(clip=settings.get("clipLimit"), tiles=settings.get("tileGridSize")),
               illumination=illum, noise_gray=dict(fit, sigma_at_mean=float(np.sqrt(max(1e-12, np.median(var)))),
                                                    median_mean=float(np.median(mean))))
    try:
        c, _, _ = load_stack(a.flat, "clahe4_512.png")
        sd = c.std(0, ddof=1)
        res["noise_clahe"] = dict(median_temporal_std=float(np.median(sd)), p90_temporal_std=float(np.quantile(sd, 0.9)),
                                  closest_gaussian_noise_severity=nearest(float(np.median(sd)), [0.02, 0.05, 0.08]))
    except SystemExit:
        res["noise_clahe"] = None
    if a.dark:
        d, _, nd = load_stack(a.dark, "gray_full.png")
        res["dark"] = dict(n_frames=nd, mean=float(d.mean()), temporal_std=float(np.median(d.std(0, ddof=1))))
    res["closest_led_hotspot_severity"] = nearest(illum["hotspot_strength"], [0.3, 0.5, 0.7])
    res["closest_illum_gradient_severity"] = nearest(illum["lr_gradient"], [0.3, 0.5, 0.7])
    (a.out / "calib_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "camera"}, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6))
        im = ax[0].imshow(nmap, cmap="viridis", vmin=0, vmax=1); ax[0].set_title("Normalize aydınlatma (model girişi)", fontsize=8)
        ax[0].axis("off"); fig.colorbar(im, ax=ax[0], fraction=0.046)
        ax[1].scatter(xs, ys, s=8)
        if fit["a"] is not None:
            t = np.linspace(xs.min(), xs.max(), 50); ax[1].plot(t, fit["a"] * t + fit["b"], lw=1)
        ax[1].set_xlabel("Ortalama yoğunluk", fontsize=7); ax[1].set_ylabel("Zamansal varyans", fontsize=7)
        ax[1].set_title("Gürültü: varyans = a·ortalama + b", fontsize=8); ax[1].tick_params(labelsize=6)
        fig.tight_layout(); fig.savefig(a.out / "calib_figure.png", dpi=200)
    except Exception as e:  # pragma: no cover
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
