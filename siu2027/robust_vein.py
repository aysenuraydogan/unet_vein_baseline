"""
Illumination-robust NIR vein segmentation (CUBITAL) — training + robustness benchmark.

Builds on mobileattention.py (same MobileNetV2-Attention U-Net, same CE+FocalTversky+SoftIoU
loss, same person-level split) and adds:

  --mode base      : reference model, mild brightness/contrast augmentation   (Model 2)
  --mode photo     : + strong photometric augmentation, single view           (Model 3)
  --mode pair      : two views per image (clean + strong), seg loss on both,
                     NO consistency term                                       (Model 4)
  --mode consist   : two views + vein-weighted symmetric-KL consistency loss   (Model 5)
  --raw-view-prob  : with probability p the strong view is built from the RAW NIR image
                     re-processed with a random CLAHE clip limit (cross-preprocessing
                     consistency, uses CUBITAL's paired raw/CLAHE images)      (Model 5b)
  --cldice-weight  : optional soft-clDice topology loss on the vein channel     (Model 6)

  L_total = L_seg + lambda * L_consistency (+ beta * L_clDice)

Sub-commands:
  python robust_vein.py train  --data-root /content/cubital512 --output runs/M5 --mode consist
  python robust_vein.py robust --data-root /content/cubital512 --checkpoint runs/M5/best_model.pt --output runs/M5/robust
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root: mobileattention.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mobileattention import (  # noqa: E402
    CLASS_NAMES, MobileAttentionUNetV2, atomic_save, confusion, freeze_encoder_batchnorm,
    load_reused_splits, read_mask, scores, seed_everything, seed_worker, segmentation_loss,
    write_json,
)
import photometric as P  # noqa: E402

try:
    from skimage.morphology import skeletonize
except ImportError:  # pragma: no cover
    skeletonize = None


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def raw_path(rel: str) -> str:
    return rel.replace("preprocessed_images/", "nir_images/")


class PairedVeinDataset(Dataset):
    """Returns (clahe_view, alt_view, raw, mask, idx). All 1xHxW in [0,1].

    alt_view = CLAHE image, or (train, with prob raw_view_prob) the raw NIR image
    re-processed with CLAHE using a random clip limit.
    """

    def __init__(self, root, rows, size=512, train=False, raw_view_prob=0.0,
                 clip_range=(1.0, 6.0), need_raw=False):
        self.root, self.rows, self.size, self.train = Path(root), rows, size, train
        self.raw_view_prob, self.clip_range = raw_view_prob, clip_range
        self.need_raw = need_raw or raw_view_prob > 0

    def __len__(self):
        return len(self.rows)

    def _load(self, rel, nearest=False):
        with Image.open(self.root / rel) as im:
            im = im.convert("L")
            if im.size != (self.size, self.size):
                im = im.resize((self.size, self.size),
                               Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)
            return im.copy()

    def __getitem__(self, i):
        r = self.rows[i]
        img = self._load(r["image"])
        mask = Image.fromarray(read_mask(self.root / r["mask"]))
        if mask.size != (self.size, self.size):
            mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        raw = self._load(raw_path(r["image"])) if self.need_raw else img

        if self.train:
            if random.random() < 0.5:
                img, mask, raw = ImageOps.mirror(img), ImageOps.mirror(mask), ImageOps.mirror(raw)
            if random.random() < 0.5:
                a = random.uniform(-10, 10)
                img = TF.rotate(img, a, interpolation=InterpolationMode.BILINEAR, fill=0)
                raw = TF.rotate(raw, a, interpolation=InterpolationMode.BILINEAR, fill=0)
                mask = TF.rotate(mask, a, interpolation=InterpolationMode.NEAREST, fill=0)

        img_np = np.asarray(img, dtype=np.uint8)
        alt_np = img_np
        if self.train and self.raw_view_prob > 0 and random.random() < self.raw_view_prob:
            alt_np = P.clahe_np(np.asarray(raw, dtype=np.uint8), random.uniform(*self.clip_range))

        t = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0)[None]
        return (t(img_np), t(alt_np), t(np.asarray(raw, dtype=np.uint8)),
                torch.from_numpy(np.asarray(mask, dtype=np.int64).copy()), i)


def make_loader(root, rows, args, train, need_raw=False, shuffle=None):
    ds = PairedVeinDataset(root, rows, args.size, train=train,
                           raw_view_prob=(args.raw_view_prob if train else 0.0),
                           need_raw=need_raw)
    g = torch.Generator().manual_seed(args.seed)
    return DataLoader(ds, batch_size=args.batch_size if train else args.eval_batch_size,
                      shuffle=train if shuffle is None else shuffle,
                      num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
                      generator=g, drop_last=train)


# -----------------------------------------------------------------------------
# Losses
# -----------------------------------------------------------------------------
def consistency_loss(logits_a, logits_b, target, vein_weight=4.0, stopgrad=False):
    """Vein-weighted symmetric KL between the two views' class distributions.

    Pixels inside a dilated GT-vein band or predicted as vein by either view get
    weight (1 + vein_weight); this keeps the 0.6%-of-pixels vein class from being
    drowned out by the trivially consistent background.
    """
    la, lb = logits_a.float().log_softmax(1), logits_b.float().log_softmax(1)
    pa, pb = la.exp(), lb.exp()
    if stopgrad:
        pa_d, la_d = pa.detach(), la.detach()
        kl = (pa_d * (la_d - lb)).sum(1)
    else:
        kl = 0.5 * ((pa * (la - lb)).sum(1) + (pb * (lb - la)).sum(1))
    with torch.no_grad():
        gt_vein = (target == 2).float()[:, None]
        band = F.max_pool2d(gt_vein, 7, 1, 3)[:, 0]
        pred_vein = ((pa[:, 2] > 0.5) | (pb[:, 2] > 0.5)).float()
        w = 1.0 + vein_weight * torch.clamp(band + pred_vein, max=1.0)
    return (w * kl).sum() / w.sum()


def _soft_erode(x):
    return torch.min(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def _soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def soft_skel(x, iters=10):
    x1 = _soft_dilate(_soft_erode(x))
    skel = F.relu(x - x1)
    for _ in range(iters):
        x = _soft_erode(x)
        x1 = _soft_dilate(_soft_erode(x))
        d = F.relu(x - x1)
        skel = skel + F.relu(d - skel * d)
    return skel


def soft_cldice_loss(logits, target, iters=10, eps=1.0):
    """Shit et al., CVPR 2021, on the vein channel."""
    pv = logits.float().softmax(1)[:, 2:3]
    tv = (target == 2).float()[:, None]
    sp, st = soft_skel(pv, iters), soft_skel(tv, iters)
    tprec = ((sp * tv).sum() + eps) / (sp.sum() + eps)
    tsens = ((st * pv).sum() + eps) / (st.sum() + eps)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


# -----------------------------------------------------------------------------
# Hard metrics
# -----------------------------------------------------------------------------
def cldice_hard(pred_v: np.ndarray, gt_v: np.ndarray):
    if skeletonize is None:
        return None
    if gt_v.sum() == 0 and pred_v.sum() == 0:
        return None
    sp, sg = skeletonize(pred_v), skeletonize(gt_v)
    tprec = (sp & gt_v).sum() / sp.sum() if sp.sum() else 0.0
    tsens = (sg & pred_v).sum() / sg.sum() if sg.sum() else 0.0
    return float(2 * tprec * tsens / (tprec + tsens)) if (tprec + tsens) > 0 else 0.0


def dice_bin(a: np.ndarray, b: np.ndarray):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else None


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
def forward_views(model, x_clean, x_alt, mode, strong_p):
    """Returns list of (logits) for the views used by the mode."""
    if mode == "base":
        return [model(P.mild_photometric(x_clean))]
    if mode == "photo":
        # single view: half of the samples get the strong perturbation
        b = x_clean.shape[0]
        use = (torch.rand(b, device=x_clean.device) < 0.5).view(-1, 1, 1, 1)
        x = torch.where(use, P.strong_photometric(x_alt, p=strong_p), P.mild_photometric(x_clean))
        return [model(x)]
    # pair / consist: clean (mild) + strong view in one forward pass (shared BN statistics)
    xa = P.mild_photometric(x_clean)
    xb = P.strong_photometric(x_alt, p=strong_p)
    out = model(torch.cat([xa, xb], 0))
    return list(out.chunk(2, 0))


def run_train_epoch(model, loader, device, cfg, args, optimizer, scaler, lam):
    model.train()
    freeze_encoder_batchnorm(model)
    sums = {"loss": 0.0, "seg": 0.0, "cons": 0.0, "cldice": 0.0}
    cm = torch.zeros(3, 3, dtype=torch.int64, device=device)
    n = 0
    for x, xalt, _, y, _ in tqdm(loader, desc="train", leave=False):
        x, xalt, y = x.to(device, non_blocking=True), xalt.to(device, non_blocking=True), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outs = forward_views(model, x, xalt, args.mode, args.strong_p)
        seg = sum(segmentation_loss(o, y, cfg)[0] for o in outs) / len(outs)
        loss = seg
        cons = torch.zeros((), device=device)
        if args.mode == "consist":
            cons = consistency_loss(outs[0], outs[1], y, args.cons_vein_weight, args.cons_stopgrad)
            loss = loss + lam * cons
        cl = torch.zeros((), device=device)
        if args.cldice_weight > 0:
            cl = sum(soft_cldice_loss(o, y) for o in outs) / len(outs)
            loss = loss + args.cldice_weight * cl
        if not torch.isfinite(loss):
            raise ValueError("loss became NaN/Inf")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        cm += confusion(outs[0].detach().argmax(1), y)
        b = len(x)
        for k, v in [("loss", loss), ("seg", seg), ("cons", cons), ("cldice", cl)]:
            sums[k] += float(v.detach()) * b
        n += b
    return {k: v / n for k, v in sums.items()}, scores(cm.cpu().numpy())


@torch.inference_mode()
def evaluate(model, loader, device, corruption=None, severity=0, collect=False, seed=0):
    """Clean (corruption=None) or corrupted evaluation. Returns pooled scores and per-image arrays."""
    model.eval()
    cm = torch.zeros(3, 3, dtype=torch.int64, device=device)
    preds = {}
    per = []
    for bi, (x, _, raw, y, idx) in enumerate(loader):
        x, raw, y = x.to(device), raw.to(device), y.to(device)
        if corruption is not None:
            x = P.apply_corruption(x, corruption, severity, raw=raw, seed=seed * 100003 + bi)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            p = model(x).argmax(1)
        cm += confusion(p, y)
        pv = (p == 2).cpu().numpy()
        gv = (y == 2).cpu().numpy()
        for j, k in enumerate(idx.tolist()):
            per.append(dict(idx=k, dice=dice_bin(pv[j], gv[j]), cldice=cldice_hard(pv[j], gv[j])))
            if collect:
                preds[k] = pv[j]
    return scores(cm.cpu().numpy()), per, preds


def build_cfg(args):
    return dict(class_weights=args.class_weights, foreground_weights=args.foreground_weights,
                ce_weight=args.ce_weight, tversky_weight=args.tversky_weight,
                iou_weight=args.iou_weight, tversky_alpha=args.tversky_alpha,
                tversky_beta=args.tversky_beta, tversky_gamma=args.tversky_gamma,
                freeze_encoder_bn=True)


def cmd_train(args):
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True       # speed on Colab; tiny nondeterminism
    torch.backends.cudnn.deterministic = False
    root = args.data_root.resolve()
    out = args.output.resolve()
    if (out / "best_model.pt").exists() and not args.resume:
        raise FileExistsError(f"{out} already has a run; use a new --output or --resume")
    out.mkdir(parents=True, exist_ok=True)

    rows = load_reused_splits(args.splits, root)
    sub = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
    print({s: len(v) for s, v in sub.items()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    tr = make_loader(root, sub["train"], args, train=True)
    va = make_loader(root, sub["val"], args, train=False)
    cfg = build_cfg(args)
    config = dict(vars(args), data_root=str(root), output=str(out), splits=str(args.splits),
                  torch=torch.__version__, model="MobileAttentionUNetV2")
    write_json(out / "config.json", {k: (str(v) if isinstance(v, Path) else v) for k, v in config.items()})
    pd.DataFrame(rows)[["image", "mask", "group", "split"]].to_csv(out / "splits.csv", index=False)

    model = MobileAttentionUNetV2(pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, stale, hist, start = -1.0, 0, [], 1
    if args.resume and (out / "last_model.pt").exists():
        ck = torch.load(out / "last_model.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"]); opt.load_state_dict(ck["optimizer_state"])
        sched.load_state_dict(ck["scheduler_state"]); scaler.load_state_dict(ck["scaler_state"])
        best, stale, hist, start = ck["best_val_vein_iou"], ck["stale"], ck["history"], ck["epoch"] + 1
        print(f"resumed at epoch {start}, best={best:.4f}")

    for ep in range(start, args.epochs + 1):
        if stale >= args.patience:
            break
        t0 = time.time()
        lam = args.cons_weight * min(1.0, ep / max(1, args.cons_warmup)) if args.mode == "consist" else 0.0
        trl, trs = run_train_epoch(model, tr, device, cfg, args, opt, scaler, lam)
        vs, _, _ = evaluate(model, va, device)
        viou = vs["vein"]["iou"] or 0.0
        sched.step(viou)
        improved = viou > best
        best, stale = (viou, 0) if improved else (best, stale + 1)
        e = dict(epoch=ep, sec=round(time.time() - t0, 1), lr=opt.param_groups[0]["lr"], lam=lam,
                 **{f"train_{k}": v for k, v in trl.items()},
                 train_vein_dice=trs["vein"]["dice"], val_vein_dice=vs["vein"]["dice"], val_vein_iou=viou)
        hist.append(e)
        pd.DataFrame(hist).to_csv(out / "training_history.csv", index=False)
        payload = dict(model_state=model.state_dict(), epoch=ep, best_val_vein_iou=best,
                       config=config | {"data_root": str(root), "output": str(out), "splits": str(args.splits)},
                       class_names=CLASS_NAMES)
        if improved:
            atomic_save(payload, out / "best_model.pt")
        atomic_save(payload | dict(optimizer_state=opt.state_dict(), scheduler_state=sched.state_dict(),
                                   scaler_state=scaler.state_dict(), stale=stale, history=hist),
                    out / "last_model.pt")
        print(f"ep {ep:03d} | {e['sec']}s | loss {trl['loss']:.4f} seg {trl['seg']:.4f} cons {trl['cons']:.4f} "
              f"| val vein Dice {_f(vs['vein']['dice'])} IoU {viou:.4f} | best {best:.4f} stale {stale}")

    # Final: clean test + robustness benchmark on the best checkpoint.
    if not args.no_robust:
        rargs = argparse.Namespace(**vars(args))
        rargs.checkpoint = out / "best_model.pt"
        rargs.output = out / "robust"
        cmd_robust(rargs)


# -----------------------------------------------------------------------------
# Robustness benchmark
# -----------------------------------------------------------------------------
def _f(v):
    return "  nan " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


def cmd_robust(args):
    root = args.data_root.resolve()
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = MobileAttentionUNetV2(pretrained=False)
    model.load_state_dict(ck["model_state"]); model.to(device)

    rows = load_reused_splits(args.splits, root)
    test = [r for r in rows if r["split"] == args.eval_split]
    loader = make_loader(root, test, args, train=False, need_raw=True, shuffle=False)
    groups = [r["group"] for r in test]

    clean, per_clean, pred_clean = evaluate(model, loader, device, collect=True)
    records = [dict(corruption="clean", severity=0, seen=None, vein_dice=clean["vein"]["dice"],
                    vein_iou=clean["vein"]["iou"], vein_precision=clean["vein"]["precision"],
                    vein_recall=clean["vein"]["recall"],
                    mean_img_dice=np.nanmean([p["dice"] if p["dice"] is not None else np.nan for p in per_clean]),
                    mean_img_cldice=np.nanmean([p["cldice"] if p["cldice"] is not None else np.nan for p in per_clean]),
                    stability_dice=1.0)]
    per_rows = [dict(corruption="clean", severity=0, group=groups[p["idx"]], **p) for p in per_clean]
    print(f"clean  vein Dice {_f(clean['vein']['dice'])}  clDice {_f(records[0]['mean_img_cldice'])}")

    for name, spec in P.CORRUPTIONS.items():
        for sev in (1, 2, 3):
            sc, per, pred = evaluate(model, loader, device, corruption=name, severity=sev, collect=True, seed=args.seed)
            stab = [dice_bin(pred[k], pred_clean[k]) for k in pred]
            stab = [s for s in stab if s is not None]
            rec = dict(corruption=name, severity=sev, seen=spec["seen"], vein_dice=sc["vein"]["dice"],
                       vein_iou=sc["vein"]["iou"], vein_precision=sc["vein"]["precision"],
                       vein_recall=sc["vein"]["recall"],
                       mean_img_dice=np.nanmean([p["dice"] if p["dice"] is not None else np.nan for p in per]),
                       mean_img_cldice=np.nanmean([p["cldice"] if p["cldice"] is not None else np.nan for p in per]),
                       stability_dice=float(np.mean(stab)) if stab else None)
            records.append(rec)
            per_rows += [dict(corruption=name, severity=sev, group=groups[p["idx"]], **p) for p in per]
            print(f"{name:16s} s{sev}  Dice {_f(rec['vein_dice'])}  clDice {_f(rec['mean_img_cldice'])}  "
                  f"stability {_f(rec['stability_dice'])}")

    df = pd.DataFrame(records)
    df.to_csv(out / "robustness.csv", index=False)
    pd.DataFrame(per_rows).to_csv(out / "robustness_per_image.csv", index=False)
    cor = df[df.corruption != "clean"]
    c0 = float(df.iloc[0].vein_dice)
    summary = dict(
        checkpoint=str(args.checkpoint), split=args.eval_split, n_images=len(test),
        clean_vein_dice=c0, clean_vein_iou=float(df.iloc[0].vein_iou),
        clean_cldice=float(df.iloc[0].mean_img_cldice),
        mean_corrupted_dice=float(cor.vein_dice.mean()),
        mean_corrupted_dice_seen=float(cor[cor.seen == True].vein_dice.mean()),     # noqa: E712
        mean_corrupted_dice_unseen=float(cor[cor.seen == False].vein_dice.mean()),  # noqa: E712
        worst_case_dice=float(cor.vein_dice.min()),
        worst_case=str(cor.loc[cor.vein_dice.idxmin(), "corruption"]) + "_s" + str(int(cor.loc[cor.vein_dice.idxmin(), "severity"])),
        relative_drop_pct=float(100 * (c0 - cor.vein_dice.mean()) / c0),
        mean_stability_dice=float(cor.stability_dice.mean()),
        mean_corrupted_cldice=float(cor.mean_img_cldice.mean()),
        parameters=int(sum(p.numel() for p in model.parameters())),
    )
    summary = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in summary.items()}
    write_json(out / "robust_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


# -----------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--data-root", type=Path, required=True)
        q.add_argument("--splits", type=Path, default=None,
                       help="default: <data-root>/splits_person_mobile_v2.csv (person-level)")
        q.add_argument("--output", type=Path, required=True)
        q.add_argument("--size", type=int, default=512)
        q.add_argument("--batch-size", type=int, default=8)
        q.add_argument("--eval-batch-size", type=int, default=16)
        q.add_argument("--num-workers", type=int, default=4)
        q.add_argument("--seed", type=int, default=42)
        q.add_argument("--raw-view-prob", type=float, default=0.0)
        q.add_argument("--eval-split", default="test", choices=["val", "test"])

    t = sp.add_parser("train"); common(t)
    t.add_argument("--mode", choices=["base", "photo", "pair", "consist"], default="consist")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--patience", type=int, default=12)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--strong-p", type=float, default=0.5, help="per-op probability in strong aug")
    t.add_argument("--cons-weight", type=float, default=1.0, help="lambda")
    t.add_argument("--cons-warmup", type=int, default=5, help="epochs to ramp lambda 0->max")
    t.add_argument("--cons-vein-weight", type=float, default=4.0)
    t.add_argument("--cons-stopgrad", action="store_true")
    t.add_argument("--cldice-weight", type=float, default=0.0, help="beta")
    t.add_argument("--class-weights", type=float, nargs=3, default=[0.20, 0.60, 2.20])
    t.add_argument("--foreground-weights", type=float, nargs=2, default=[0.30, 0.70])
    t.add_argument("--ce-weight", type=float, default=0.30)
    t.add_argument("--tversky-weight", type=float, default=0.50)
    t.add_argument("--iou-weight", type=float, default=0.20)
    t.add_argument("--tversky-alpha", type=float, default=0.40)
    t.add_argument("--tversky-beta", type=float, default=0.60)
    t.add_argument("--tversky-gamma", type=float, default=1.33)
    t.add_argument("--no-pretrained", action="store_true", help="only for offline smoke tests")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--no-robust", action="store_true")

    r = sp.add_parser("robust"); common(r)
    r.add_argument("--checkpoint", type=Path, required=True)
    return p


def main():
    args = build_parser().parse_args()
    if args.splits is None:
        args.splits = args.data_root / "splits_person_mobile_v2.csv"
    if args.cmd == "train":
        cmd_train(args)
    else:
        cmd_robust(args)


if __name__ == "__main__":
    main()
