"""
Results aggregation + paper figures for the SİU 2027 robustness study.

  python analyze.py table   --runs RUNS --out RUNS/_paper
  python analyze.py curves  --runs RUNS --out RUNS/_paper --seed 42
  python analyze.py qual    --runs RUNS --out RUNS/_paper --data-root /content/cubital512 --seed 42

Run folder names: <MODEL>_s<SEED> (e.g. M5_consist_s42) and REF_mobile_attention_v2.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root: mobileattention.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

ORDER = ["REF_mobile_attention_v2", "M2_base", "M3_photo", "M4_pair", "M5_consist", "M5b_consist_raw", "M6_consist_cldice"]
LABELS = {"REF_mobile_attention_v2": "REF", "M2_base": "M2 temel", "M3_photo": "M3 güçlü aug.",
          "M4_pair": "M4 iki görünüm", "M5_consist": "M5 tutarlılık", "M5b_consist_raw": "M5b tutarlılık+CLAHE",
          "M6_consist_cldice": "M6 tutarlılık+clDice"}
FAMILY_TR = {"brightness_low": "Düşük parlaklık", "brightness_high": "Yüksek parlaklık", "contrast_low": "Düşük kontrast",
             "gamma_dark": "Gamma (karanlık)", "illum_gradient": "Aydınlatma gradyanı", "led_hotspot": "LED sıcak noktası",
             "gaussian_noise": "Gauss gürültüsü", "pi_like_combo": "Pi benzeri (birleşik)",
             "gaussian_blur": "Gauss bulanıklığı*", "clahe_shift": "CLAHE kayması*"}
METRICS = ["clean_vein_dice", "clean_cldice", "mean_corrupted_dice", "mean_corrupted_dice_seen",
           "mean_corrupted_dice_unseen", "worst_case_dice", "mean_stability_dice", "mean_corrupted_cldice",
           "relative_drop_pct"]


def split_name(run_dir: str):
    m = re.match(r"(.+)_s(\d+)$", run_dir)
    return (m.group(1), int(m.group(2))) if m else (run_dir, None)


def load_summaries(runs: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(runs.glob("*/robust/robust_summary.json")):
        model, seed = split_name(f.parent.parent.name)
        d = json.loads(f.read_text())
        d.update(model=model, seed=seed)
        rows.append(d)
    if not rows:
        raise SystemExit(f"no robust_summary.json under {runs}")
    return pd.DataFrame(rows)


def cmd_table(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load_summaries(Path(a.runs))
    g = df.groupby("model")[METRICS]
    mean, std, n = g.mean(), g.std(ddof=1), g.size().rename("n_seeds")
    tab = mean.join(std, rsuffix="_std").join(n)
    tab = tab.reindex([m for m in ORDER if m in tab.index] + [m for m in tab.index if m not in ORDER])
    tab.to_csv(out / "summary_mean_std.csv")
    df.to_csv(out / "summary_all_runs.csv", index=False)

    def pm(m, k, scale=1.0, nd=3):
        v = tab.loc[m, k] * scale
        s = tab.loc[m, f"{k}_std"] * scale if f"{k}_std" in tab.columns else np.nan
        return f"{v:.{nd}f}" if (np.isnan(s) or tab.loc[m, 'n_seeds'] < 2) else f"{v:.{nd}f} ± {s:.{nd}f}"

    cols = [("clean_vein_dice", "Temiz Dice"), ("clean_cldice", "Temiz clDice"),
            ("mean_corrupted_dice_seen", "Bozulmuş Dice (görülen)"),
            ("mean_corrupted_dice_unseen", "Bozulmuş Dice (görülmeyen)"),
            ("worst_case_dice", "En kötü Dice"), ("mean_stability_dice", "Kararlılık")]
    lines = ["| Model | n | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for m in tab.index:
        lines.append(f"| {LABELS.get(m, m)} | {int(tab.loc[m, 'n_seeds'])} | " + " | ".join(pm(m, k) for k, _ in cols) + " |")
    md = "\n".join(lines)
    (out / "summary_table.md").write_text(md, encoding="utf-8")

    # LaTeX (booktabs) for the IEEE template
    tex = ["\\begin{table}[t]", "\\centering", "\\caption{CUBITAL test kümesinde damar segmentasyonu (302 görüntü). "
           "Bozulmuş: 10 bozulma ailesi $\\times$ 3 şiddet. * eğitimde görülmeyen.}", "\\label{tab:results}",
           "\\resizebox{\\columnwidth}{!}{", "\\begin{tabular}{lcccccc}", "\\toprule",
           "Model & Temiz & clDice & Görülen & Görülmeyen* & En kötü & Kararlılık \\\\", "\\midrule"]
    for m in tab.index:
        tex.append(LABELS.get(m, m) + " & " + " & ".join(pm(m, k).replace("±", "$\\pm$") for k, _ in cols) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (out / "summary_table.tex").write_text("\n".join(tex), encoding="utf-8")
    print(md)

    # Paired per-image test: M5 vs M3 / M4 (seed-matched), Wilcoxon on per-person mean Dice under corruption
    try:
        from scipy.stats import wilcoxon
        runs = Path(a.runs)
        res = []
        for base in ["M3_photo", "M4_pair", "M2_base"]:
            for seed in sorted(df.seed.dropna().unique()):
                fa = runs / f"M5_consist_s{int(seed)}/robust/robustness_per_image.csv"
                fb = runs / f"{base}_s{int(seed)}/robust/robustness_per_image.csv"
                if not (fa.exists() and fb.exists()):
                    continue
                pa, pb = pd.read_csv(fa), pd.read_csv(fb)
                pa, pb = [p[p.corruption != "clean"].groupby("group").dice.mean() for p in (pa, pb)]
                j = pa.index.intersection(pb.index)
                st = wilcoxon(pa[j], pb[j])
                res.append(dict(a="M5_consist", b=base, seed=int(seed), n_persons=len(j),
                                mean_diff=float((pa[j] - pb[j]).mean()), p_value=float(st.pvalue)))
        if res:
            pd.DataFrame(res).to_csv(out / "wilcoxon_person_level.csv", index=False)
            print(pd.DataFrame(res).to_string(index=False))
    except Exception as e:  # pragma: no cover
        print("wilcoxon skipped:", e)


def cmd_curves(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = Path(a.runs)
    data = {}
    for m in ORDER:
        d = runs / (m if m.startswith("REF") else f"{m}_s{a.seed}") / "robust" / "robustness.csv"
        if d.exists():
            data[m] = pd.read_csv(d)
    fams = list(FAMILY_TR)
    fig, axes = plt.subplots(2, 5, figsize=(7.16, 3.3), sharey=True)
    for ax, fam in zip(axes.ravel(), fams):
        for m, df in data.items():
            c0 = df[df.corruption == "clean"].vein_dice.iloc[0]
            s = df[df.corruption == fam].sort_values("severity")
            ax.plot([0, 1, 2, 3], [c0] + s.vein_dice.tolist(), marker="o", ms=2.5, lw=1.1, label=LABELS.get(m, m))
        ax.set_title(FAMILY_TR[fam], fontsize=7)
        ax.set_xticks([0, 1, 2, 3]); ax.tick_params(labelsize=6); ax.set_ylim(0, 0.75); ax.grid(alpha=0.3, lw=0.4)
    for ax in axes[:, 0]:
        ax.set_ylabel("Damar Dice", fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("Şiddet", fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"robustness_curves_s{a.seed}.{ext}", dpi=300)
    print("saved", out / f"robustness_curves_s{a.seed}.pdf")


def cmd_qual(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from mobileattention import MobileAttentionUNetV2, load_reused_splits
    import photometric as P
    from robust_vein import PairedVeinDataset

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs, root = Path(a.runs), Path(a.data_root)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for m in ["M2_base", "M3_photo", "M5_consist"]:
        ck = runs / f"{m}_s{a.seed}" / "best_model.pt"
        if ck.exists():
            net = MobileAttentionUNetV2(pretrained=False)
            net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state"])
            models[m] = net.to(dev).eval()
    rows = [r for r in load_reused_splits(root / "splits_person_mobile_v2.csv", root) if r["split"] == "test"]
    ds = PairedVeinDataset(root, rows, 512, train=False, need_raw=True)
    # deterministic pick: test images with the largest vein area (clearly visible structure)
    areas = [(int((ds[i][3] == 2).sum()), i) for i in range(len(ds))]
    picks = [i for _, i in sorted(areas, reverse=True)[: a.n * 5: 5]][: a.n]
    conds = [("clean", 0, "Temiz"), ("pi_like_combo", 2, "Pi benzeri s2"), ("gaussian_noise", 2, "Gürültü s2"),
             ("gaussian_blur", 2, "Bulanıklık s2*")]
    ncol = 2 + len(models)
    fig, axes = plt.subplots(len(conds) * len(picks), ncol, figsize=(1.4 * ncol, 0.75 * len(conds) * len(picks)))
    axes = np.atleast_2d(axes)
    r = 0
    for i in picks:
        x, _, raw, y, _ = ds[i]
        for cname, sev, title in conds:
            xb = x[None].to(dev)
            if cname != "clean":
                xb = P.apply_corruption(xb, cname, sev, raw=raw[None].to(dev), seed=i)
            ys, xs = np.nonzero(y.numpy() > 0)
            pad = 16
            y0_, y1_ = max(0, ys.min() - pad), min(512, ys.max() + pad)
            x0_, x1_ = max(0, xs.min() - pad), min(512, xs.max() + pad)
            crop = lambda a: a[y0_:y1_, x0_:x1_]
            gt = (y == 2).numpy()
            panels = [(crop(xb[0, 0].cpu().numpy()), f"Girdi: {title}"), (crop(gt).astype(float), "Etiket")]
            with torch.inference_mode():
                for m, net in models.items():
                    p = net(xb).argmax(1)[0].cpu().numpy() == 2
                    err = np.zeros(gt.shape + (3,))
                    err[p & gt] = (1, 1, 1)          # doğru damar
                    err[p & ~gt] = (0.9, 0.2, 0.2)   # fazla (FP)
                    err[~p & gt] = (0.2, 0.5, 1.0)   # kaçırılan (FN)
                    panels.append((crop(err), LABELS[m]))
            for c, (img, t) in enumerate(panels):
                ax = axes[r, c]
                ax.imshow(img, cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
                if r == 0 or c == 0:
                    ax.set_title(t, fontsize=6)
            r += 1
    fig.text(0.5, 0.002, "beyaz: doğru damar · kırmızı: fazla (FP) · mavi: kaçırılan (FN)", ha="center", fontsize=6)
    fig.tight_layout(pad=0.2, rect=(0, 0.015, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"qualitative_s{a.seed}.{ext}", dpi=300)
    print("saved", out / f"qualitative_s{a.seed}.pdf")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    for name in ["table", "curves", "qual"]:
        q = sp.add_parser(name)
        q.add_argument("--runs", required=True)
        q.add_argument("--out", required=True)
        q.add_argument("--seed", type=int, default=42)
        q.add_argument("--data-root", default="/content/cubital512")
        q.add_argument("--n", type=int, default=2)
    a = p.parse_args()
    {"table": cmd_table, "curves": cmd_curves, "qual": cmd_qual}[a.cmd](a)


if __name__ == "__main__":
    main()
