"""
Evaluation-only analyses for the SİU 2027 paper (no training).

  python eval_extra.py run     --runs RUNS --data-root /content/cubital512 --out RUNS/_extra
  python eval_extra.py summary --runs RUNS --out RUNS/_extra

`run` evaluates every checkpoint on the held-out test split under
  * the original 10 corruption families x 3 severities (photometric.CORRUPTIONS),
  * 5 NEW unseen families x 3 severities (JPEG, motion blur, down-sampling,
    salt & pepper, defocus) that appear neither in training nor in the paper's first benchmark,
and reports, besides whole-image vein Dice, the vein Dice inside the antecubital-fossa (ACF)
bounding box from dataset.csv.  For M2 and M5 checkpoints it also repeats everything with two
test-time pre-processing baselines (percentile stretch, re-applied CLAHE).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root: mobileattention.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mobileattention import MobileAttentionUNetV2, load_reused_splits, read_mask  # noqa: E402
import photometric as P  # noqa: E402

SX, SY = 512 / 1920, 512 / 1080   # ACF bbox: original pixels -> 512x512

# ----------------------------------------------------------------------------- new unseen corruptions
NEW = {
    "jpeg":         [30, 15, 7],          # JPEG quality
    "motion_blur":  [7, 13, 21],          # horizontal kernel length (px)
    "downsample":   [2, 3, 4],            # down/up-sampling factor
    "salt_pepper":  [0.01, 0.03, 0.06],   # fraction of pixels
    "defocus":      [2, 4, 6],            # disk radius (px)
}


def _conv(x, k):
    k = torch.as_tensor(k, dtype=x.dtype, device=x.device)[None, None]
    ph, pw = k.shape[-2] // 2, k.shape[-1] // 2
    return F.conv2d(F.pad(x, (pw, pw, ph, ph), mode="reflect"), k).clamp(0, 1)


def apply_new(x, name, sev, seed=0):
    lv = NEW[name][sev - 1]
    if name == "jpeg":
        out = []
        for im in x:
            u8 = (im[0].cpu().numpy() * 255).round().astype(np.uint8)
            ok, enc = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(lv)])
            out.append(torch.from_numpy(cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255)[None])
        return torch.stack(out).to(x.device)
    if name == "motion_blur":
        k = np.zeros((1, lv), np.float32); k[0, :] = 1 / lv
        return _conv(x, k)
    if name == "downsample":
        h, w = x.shape[-2:]
        y = F.interpolate(x, size=(h // lv, w // lv), mode="area")
        return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False).clamp(0, 1)
    if name == "salt_pepper":
        g = torch.Generator(device="cpu").manual_seed(seed)
        u = torch.rand(x.shape, generator=g).to(x.device)
        y = x.clone(); y[u < lv / 2] = 0.0; y[u > 1 - lv / 2] = 1.0
        return y
    if name == "defocus":
        r = int(lv); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        k = ((xx ** 2 + yy ** 2) <= r * r).astype(np.float32); k /= k.sum()
        return _conv(x, k)
    raise KeyError(name)


# ----------------------------------------------------------------------------- test-time pre-processing baselines
def tt_stretch(x):
    lo = torch.quantile(x.flatten(1), 0.01, dim=1).view(-1, 1, 1, 1)
    hi = torch.quantile(x.flatten(1), 0.99, dim=1).view(-1, 1, 1, 1)
    return ((x - lo) / (hi - lo).clamp_min(1e-3)).clamp(0, 1)


def tt_reclahe(x):
    out = []
    for im in x:
        u8 = (im[0].cpu().numpy() * 255).round().astype(np.uint8)
        out.append(torch.from_numpy(P.clahe_np(u8, 2.0).astype(np.float32) / 255)[None])
    return torch.stack(out).to(x.device)


TT = {"none": lambda x: x, "stretch": tt_stretch, "reclahe": tt_reclahe}


# ----------------------------------------------------------------------------- data
def load_test(root: Path):
    rows = [r for r in load_reused_splits(root / "splits_person_mobile_v2.csv", root) if r["split"] == "test"]
    meta = pd.read_csv(root / "dataset.csv")
    meta["key"] = meta["preprocessed_image"].str.replace("\\", "/", regex=False)
    meta = meta.set_index("key")
    X, R, Y, BOX, G = [], [], [], [], []
    for r in rows:
        X.append(np.asarray(Image.open(root / r["image"]).convert("L"), np.float32) / 255)
        R.append(np.asarray(Image.open(root / r["image"].replace("preprocessed_images/", "nir_images/")).convert("L"),
                            np.float32) / 255)
        Y.append(read_mask(root / r["mask"]))
        m = meta.loc[r["image"]]
        BOX.append((int(m.acf_bbox_x1 * SX), int(math.ceil(m.acf_bbox_x2 * SX)),
                    int(m.acf_bbox_y1 * SY), int(math.ceil(m.acf_bbox_y2 * SY))))
        G.append(r["group"])
    t = lambda a: torch.from_numpy(np.stack(a))[:, None]
    roi = torch.zeros(len(rows), 512, 512, dtype=torch.bool)
    for i, (x1, x2, y1, y2) in enumerate(BOX):
        roi[i, y1:y2, x1:x2] = True
    return t(X), t(R), torch.from_numpy(np.stack(Y)).long(), roi, G


def checkpoints(runs: Path):
    out = []
    for d in sorted(runs.iterdir()):
        if (d / "best_model.pt").exists() and d.name[:1] == "M":
            out.append((d.name, d / "best_model.pt"))
    return out


# ----------------------------------------------------------------------------- run
@torch.inference_mode()
def predict(model, x, bs=16):
    ps = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", enabled=x.is_cuda):
            ps.append(model(x[i:i + bs]).argmax(1))
    return torch.cat(ps)


def stats(pred_v, gt_v, roi):
    tp = (pred_v & gt_v).sum().item(); fp = (pred_v & ~gt_v).sum().item(); fn = (~pred_v & gt_v).sum().item()
    rp, rg = pred_v & roi[:, None, :, :].squeeze(1), gt_v & roi
    atp = (rp & rg).sum().item(); afp = (rp & ~rg).sum().item(); afn = (~rp & rg).sum().item()
    d = lambda a, b, c: 2 * a / (2 * a + b + c) if (2 * a + b + c) else float("nan")
    return d(tp, fp, fn), d(atp, afp, afn)


def cmd_run(a):
    runs, root, out = Path(a.runs), Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, R, Y, ROI, G = load_test(root)
    if a.limit:
        X, R, Y, ROI, G = X[:a.limit], R[:a.limit], Y[:a.limit], ROI[:a.limit], G[:a.limit]
    X, R, Y, ROI = X.to(dev), R.to(dev), Y.to(dev), ROI.to(dev)
    gt = Y == 2
    print("test images", len(X), "ACF vein pixels share", float((gt & ROI).sum() / gt.sum()))

    ckpts = checkpoints(runs)
    ref = root / "ref_mobile_attention_v2_best.pt"
    if ref.exists():
        ckpts.insert(0, ("REF_mobile_attention_v2", ref))
    conds = [("clean", 0, "orig")] + [(n, s, "orig") for n in P.CORRUPTIONS for s in (1, 2, 3)] \
        + [(n, s, "new") for n in NEW for s in (1, 2, 3)]

    for name, ck in ckpts:
        tts = ["none", "stretch", "reclahe"] if (name.startswith("M2_") or name.startswith("M5_consist")) else ["none"]
        model = MobileAttentionUNetV2(pretrained=False)
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state"])
        model.to(dev).eval()
        for tt in tts:
            f = out / f"{name}__{tt}.csv"
            if f.exists():
                print("skip", f.name); continue
            recs, clean_pred = [], None
            for cname, sev, fam in conds:
                if cname == "clean":
                    xc = X
                elif fam == "orig":
                    xc = torch.cat([P.apply_corruption(X[i:i + 16], cname, sev, raw=R[i:i + 16], seed=a.seed * 100003 + i // 16)
                                    for i in range(0, len(X), 16)])
                else:
                    xc = torch.cat([apply_new(X[i:i + 16], cname, sev, seed=a.seed * 100003 + i // 16)
                                    for i in range(0, len(X), 16)])
                pv = predict(model, TT[tt](xc)) == 2
                if cname == "clean":
                    clean_pred = pv
                dice, acf = stats(pv, gt, ROI)
                st = 2 * (pv & clean_pred).sum().item() / max(1, (pv.sum() + clean_pred.sum()).item())
                recs.append(dict(model=name, tt=tt, corruption=cname, severity=sev, family=fam,
                                 seen=(P.CORRUPTIONS[cname]["seen"] if fam == "orig" and cname != "clean" else
                                       (None if cname == "clean" else False)),
                                 vein_dice=dice, acf_vein_dice=acf, stability=st))
            pd.DataFrame(recs).to_csv(f, index=False)
            df = pd.DataFrame(recs)
            print(f"{name:26s} {tt:8s} clean {df.vein_dice.iloc[0]:.4f} ACF {df.acf_vein_dice.iloc[0]:.4f} | "
                  f"orig-corr {df[(df.family=='orig')&(df.severity>0)].vein_dice.mean():.4f} "
                  f"new-unseen {df[df.family=='new'].vein_dice.mean():.4f}")


# ----------------------------------------------------------------------------- summary
def model_key(n):
    return n.rsplit("_s", 1)[0] if n[:1] == "M" else n


def cmd_summary(a):
    out = Path(a.out)
    df = pd.concat([pd.read_csv(f) for f in sorted(out.glob("*__*.csv"))])
    df["mkey"] = df.model.map(model_key)
    cor = df[df.severity > 0]

    def agg(g):
        clean = g[g.severity == 0]
        c = g[g.severity > 0]
        return pd.Series(dict(
            clean=clean.vein_dice.mean(), acf_clean=clean.acf_vein_dice.mean(),
            orig_seen=c[(c.family == "orig") & (c.seen == True)].vein_dice.mean(),       # noqa: E712
            orig_unseen=c[(c.family == "orig") & (c.seen == False)].vein_dice.mean(),    # noqa: E712
            new_unseen=c[c.family == "new"].vein_dice.mean(),
            all_unseen=c[c.seen == False].vein_dice.mean(),                              # noqa: E712
            sev3_all=c[c.severity == 3].vein_dice.mean(),
            acf_corrupted=c.acf_vein_dice.mean(),
            stability=c.stability.mean()))

    per_run = df.groupby(["mkey", "model", "tt"]).apply(agg).reset_index()
    per_run.to_csv(out / "extra_per_run.csv", index=False)
    tab = per_run.drop(columns=["model"]).groupby(["mkey", "tt"]).agg(["mean", "std", "count"])
    tab.columns = ["_".join(c) for c in tab.columns]
    tab = tab.reset_index()
    tab.to_csv(out / "extra_summary.csv", index=False)

    # severity breakdown (tt=none): mean vein Dice per severity over all 25 families
    sev = (cor[cor.tt == "none"].groupby(["mkey", "model", "severity"]).vein_dice.mean()
           .groupby(["mkey", "severity"]).agg(["mean", "std"]).unstack("severity"))
    sev.to_csv(out / "extra_by_severity.csv")
    fam = (cor[cor.tt == "none"].groupby(["mkey", "corruption"]).vein_dice.mean().unstack("mkey"))
    fam.to_csv(out / "extra_by_family.csv")

    cols = ["clean", "acf_clean", "orig_seen", "orig_unseen", "new_unseen", "sev3_all", "acf_corrupted", "stability"]
    show = tab[["mkey", "tt"] + [f"{c}_mean" for c in cols] + ["clean_count"]].round(4)
    print(show.to_string(index=False))
    print("\nBy severity (tt=none):\n", sev.round(4).to_string())
    # paired person-level test is not possible from pooled numbers; seeds give the spread.
    summary = {"rows": show.to_dict(orient="records")}
    (out / "extra_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--runs", required=True); r.add_argument("--data-root", required=True)
    r.add_argument("--out", required=True); r.add_argument("--seed", type=int, default=42); r.add_argument("--limit", type=int, default=0)
    s = sp.add_parser("summary"); s.add_argument("--runs", required=True); s.add_argument("--out", required=True)
    a = p.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
