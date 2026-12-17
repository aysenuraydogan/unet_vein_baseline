"""
Reliability alarm + frequency-sensitivity analyses (evaluation only, no training).

  python eval_reliability.py run     --runs RUNS --data-root /content/cubital512 --out RUNS/_reliab
  python eval_reliability.py summary --out RUNS/_reliab

1) Reliability alarm. For every test image under clean + severity-2/3 corruptions, the model is
   run on the image and on K light test-time perturbations (h-flip, ±10% brightness, gamma 0.9,
   noise σ=0.01). Disagreement = 1 - mean Dice(pred_base, pred_perturbed) on the vein class.
   We report how well disagreement flags failures (per-image vein Dice < 0.5): AUROC, Spearman ρ
   with Dice, and the pooled vein Dice after rejecting the 10/20/30 % most uncertain images.
2) Frequency sensitivity. Vein Dice under (a) ideal low-pass filtering with radius r cycles/image,
   and (b) additive band-limited Gaussian noise (std 0.05) restricted to one radial frequency band.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root: mobileattention.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mobileattention import MobileAttentionUNetV2  # noqa: E402
import photometric as P  # noqa: E402
from eval_extra import load_test, predict  # noqa: E402

COND = [("clean", 0)] + [(n, s) for n in P.CORRUPTIONS for s in (2, 3)]
LOWPASS = [8, 16, 32, 64, 128]
BANDS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)]


def dice_per_image(p, g):
    inter = (p & g).flatten(1).sum(1).float()
    s = p.flatten(1).sum(1).float() + g.flatten(1).sum(1).float()
    d = torch.where(s > 0, 2 * inter / s.clamp_min(1), torch.ones_like(s))
    return d


def tta_views(x):
    return [torch.flip(x, dims=[-1]),
            P.brightness(x, 1.1), P.brightness(x, 0.9),
            P.gamma(x, 0.9),
            (x + 0.01 * torch.randn_like(x)).clamp(0, 1)]


def radial(h, w, dev):
    fy = torch.fft.fftfreq(h, d=1 / h, device=dev).abs()
    fx = torch.fft.fftfreq(w, d=1 / w, device=dev).abs()
    return torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)


def lowpass(x, r):
    R = radial(*x.shape[-2:], x.device)
    X = torch.fft.fft2(x)
    return torch.fft.ifft2(X * (R <= r)).real.clamp(0, 1)


def band_noise(x, lo, hi, std=0.05, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = torch.randn(x.shape, generator=g).to(x.device)
    R = radial(*x.shape[-2:], x.device)
    n = torch.fft.ifft2(torch.fft.fft2(n) * ((R >= lo) & (R < hi))).real
    n = n / n.flatten(1).std(1).view(-1, 1, 1, 1).clamp_min(1e-8) * std
    return (x + n).clamp(0, 1)


def auroc(score, label):
    """AUROC of `score` for positive `label` (Mann-Whitney)."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cmd_run(a):
    runs, root, out = Path(a.runs), Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, R, Y, ROI, G = load_test(root)
    if a.limit:
        X, R, Y, ROI, G = X[:a.limit], R[:a.limit], Y[:a.limit], ROI[:a.limit], G[:a.limit]
    X, R, Y = X.to(dev), R.to(dev), Y.to(dev)
    gt = Y == 2
    ckpts = [(d.name, d / "best_model.pt") for d in sorted(runs.iterdir())
             if d.name[:2] in ("M2", "M3", "M4", "M5") and not d.name.startswith("M5b") and (d / "best_model.pt").exists()]
    for name, ck in ckpts:
        f1, f2 = out / f"{name}__reliab.csv", out / f"{name}__freq.csv"
        if f1.exists() and f2.exists():
            print("skip", name); continue
        torch.manual_seed(0)
        model = MobileAttentionUNetV2(pretrained=False)
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state"])
        model.to(dev).eval()
        rows = []
        for cname, sev in COND:
            xc = X if cname == "clean" else torch.cat(
                [P.apply_corruption(X[i:i + 16], cname, sev, raw=R[i:i + 16], seed=a.seed * 100003 + i // 16)
                 for i in range(0, len(X), 16)])
            base = predict(model, xc) == 2
            d = dice_per_image(base, gt)
            agree = []
            for k, v in enumerate(tta_views(xc)):
                pv = predict(model, v) == 2
                if k == 0:
                    pv = torch.flip(pv, dims=[-1])
                agree.append(dice_per_image(pv, base))
            dis = 1 - torch.stack(agree).mean(0)
            tp = (base & gt).flatten(1).sum(1); fp = (base & ~gt).flatten(1).sum(1); fn = (~base & gt).flatten(1).sum(1)
            for i in range(len(X)):
                rows.append(dict(model=name, corruption=cname, severity=sev, img=i, group=G[i],
                                 dice=float(d[i]), disagreement=float(dis[i]),
                                 tp=int(tp[i]), fp=int(fp[i]), fn=int(fn[i])))
        pd.DataFrame(rows).to_csv(f1, index=False)

        fr = []
        for r in LOWPASS:
            xc = torch.cat([lowpass(X[i:i + 16], r) for i in range(0, len(X), 16)])
            p = predict(model, xc) == 2
            tp = (p & gt).sum().item(); fp = (p & ~gt).sum().item(); fn = (~p & gt).sum().item()
            fr.append(dict(model=name, kind="lowpass", param=r, vein_dice=2 * tp / max(1, 2 * tp + fp + fn)))
        for lo, hi in BANDS:
            xc = torch.cat([band_noise(X[i:i + 16], lo, hi, seed=a.seed * 1009 + i // 16) for i in range(0, len(X), 16)])
            p = predict(model, xc) == 2
            tp = (p & gt).sum().item(); fp = (p & ~gt).sum().item(); fn = (~p & gt).sum().item()
            fr.append(dict(model=name, kind="band_noise", param=f"{lo}-{hi}", vein_dice=2 * tp / max(1, 2 * tp + fp + fn)))
        pd.DataFrame(fr).to_csv(f2, index=False)
        df = pd.DataFrame(rows)
        print(f"{name:20s} AUROC(fail<0.5)={auroc(df.disagreement, df.dice < 0.5):.3f} "
              f"| freq: " + " ".join(f"{r['param']}:{r['vein_dice']:.3f}" for r in fr))


def mkey(n):
    return n.rsplit("_s", 1)[0]


def cmd_summary(a):
    out = Path(a.out)
    rel = pd.concat([pd.read_csv(f) for f in sorted(out.glob("*__reliab.csv"))])
    res = []
    for name, df in rel.groupby("model"):
        rho = df[["disagreement", "dice"]].corr(method="spearman").iloc[0, 1]
        rec = dict(model=name, mkey=mkey(name), auroc_fail05=auroc(df.disagreement, df.dice < 0.5),
                   auroc_fail03=auroc(df.disagreement, df.dice < 0.3), spearman=rho,
                   fail_rate05=float((df.dice < 0.5).mean()))
        order = df.sort_values("disagreement")
        for rej in (0.0, 0.1, 0.2, 0.3):
            keep = order.iloc[: int(round(len(order) * (1 - rej)))]
            tp, fp, fn = keep.tp.sum(), keep.fp.sum(), keep.fn.sum()
            rec[f"dice_reject{int(rej * 100)}"] = 2 * tp / max(1, 2 * tp + fp + fn)
        res.append(rec)
    r = pd.DataFrame(res)
    r.to_csv(out / "reliability_per_run.csv", index=False)
    agg = r.drop(columns=["model"]).groupby("mkey").agg(["mean", "std"]).round(4)
    agg.to_csv(out / "reliability_summary.csv")
    print(agg.to_string())

    fq = pd.concat([pd.read_csv(f) for f in sorted(out.glob("*__freq.csv"))])
    fq["mkey"] = fq.model.map(mkey)
    ft = fq.groupby(["kind", "param", "mkey"]).vein_dice.agg(["mean", "std"]).unstack("mkey").round(4)
    ft.to_csv(out / "frequency_summary.csv")
    print(ft.to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        lab = {"M2_base": "M2 temel", "M3_photo": "M3 güçlü aug.", "M4_pair": "M4 iki görünüm", "M5_consist": "M5 tutarlılık"}
        fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.2))
        bn = fq[fq.kind == "band_noise"]
        bands = [f"{lo}-{hi}" for lo, hi in BANDS]
        for m in ["M2_base", "M3_photo", "M4_pair", "M5_consist"]:
            s = bn[bn.mkey == m].groupby("param").vein_dice.mean().reindex(bands)
            ax[0].plot(range(len(bands)), s.values, marker="o", ms=3, lw=1.2, label=lab[m])
        ax[0].set_xticks(range(len(bands))); ax[0].set_xticklabels(bands, fontsize=6)
        ax[0].set_xlabel("Gürültü bandı (döngü/görüntü)", fontsize=7); ax[0].set_ylabel("Damar Dice", fontsize=7)
        ax[0].tick_params(labelsize=6); ax[0].grid(alpha=0.3, lw=0.4)
        # risk-coverage for seed-averaged models
        for m in ["M2_base", "M3_photo", "M4_pair", "M5_consist"]:
            sub = r[r.mkey == m]
            ys = [sub[f"dice_reject{k}"].mean() for k in (0, 10, 20, 30)]
            ax[1].plot([100, 90, 80, 70], ys, marker="o", ms=3, lw=1.2, label=lab[m])
        ax[1].invert_xaxis(); ax[1].set_xlabel("Kapsama (%)", fontsize=7); ax[1].set_ylabel("Damar Dice (kabul edilen)", fontsize=7)
        ax[1].tick_params(labelsize=6); ax[1].grid(alpha=0.3, lw=0.4)
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, fontsize=6, frameon=False)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        for ext in ("pdf", "png"):
            fig.savefig(out / f"reliability_frequency.{ext}", dpi=300)
        print("saved figure")
    except Exception as e:  # pragma: no cover
        print("figure skipped:", e)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--runs", required=True); r.add_argument("--data-root", required=True)
    r.add_argument("--out", required=True); r.add_argument("--seed", type=int, default=42); r.add_argument("--limit", type=int, default=0)
    s = sp.add_parser("summary"); s.add_argument("--out", required=True)
    a = p.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
