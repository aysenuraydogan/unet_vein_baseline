"""
MobileAttention U-Net for 3-class NIR vein segmentation.

Local Windows-oriented training script.
Default assumption when this file is placed inside `damar_data`:
    damar_data/
      mobileattention.py
      final_dataset/
        dataset.csv                 # optional but preferred
        preprocessed_images/        # or nir_images/
        masks/
      runs/

Classes:
    0 = background
    1 = arm
    2 = vein

Model:
    MobileNetV2 encoder + lightweight depthwise-separable U-Net decoder
    + additive attention gates on encoder skip connections.

Default loss:
    0.30 * Weighted Cross Entropy
  + 0.50 * Focal Tversky
  + 0.20 * Soft IoU

The script can reuse an existing splits.csv for a fair comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from tqdm import tqdm

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchvision.transforms import functional as TF, InterpolationMode


CLASS_NAMES = ["background", "arm", "vein"]
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % (2**32)
    np.random.seed(s)
    random.seed(s)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        # Some PNG masks may be stored as RGB even though all channels are equal.
        if np.all(a[..., 0] == a[..., 1]) and np.all(a[..., 0] == a[..., 2]):
            a = a[..., 0]
        else:
            raise ValueError(f"Mask must be single-channel 0/1/2: {path}; shape={a.shape}")
    unique = np.unique(a)
    if not np.isin(unique, [0, 1, 2]).all():
        raise ValueError(
            f"Mask values must be 0/1/2: {path}; found={unique[:20].tolist()}"
        )
    return a.astype(np.uint8)


def normalize_rel_path(value: str) -> str:
    rel = Path(str(value).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Dataset paths must be relative to data_root: {value}")
    return rel.as_posix()


def find_existing(root: Path, candidates: Sequence[str]) -> Optional[str]:
    for c in candidates:
        c = normalize_rel_path(c)
        if (root / c).is_file():
            return c
    return None


# -----------------------------------------------------------------------------
# Dataset / split discovery
# -----------------------------------------------------------------------------
def load_reused_splits(path: Path, data_root: Path) -> List[dict]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    needed = {"image", "mask", "split"}
    if not needed.issubset(frame.columns):
        raise ValueError(f"{path} must contain columns: image, mask, split")
    if "group" not in frame.columns:
        frame["group"] = frame["image"]

    rows = []
    for rec in frame[["image", "mask", "group", "split"]].to_dict("records"):
        rec["image"] = normalize_rel_path(rec["image"])
        rec["mask"] = normalize_rel_path(rec["mask"])
        rec["group"] = str(rec["group"])
        rec["split"] = str(rec["split"]).lower().strip()
        if rec["split"] not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split value: {rec['split']}")
        if not (data_root / rec["image"]).is_file():
            raise FileNotFoundError(data_root / rec["image"])
        if not (data_root / rec["mask"]).is_file():
            raise FileNotFoundError(data_root / rec["mask"])
        rows.append(rec)
    return rows


def load_dataset_csv(data_root: Path, csv_path: Path, seed: int,
                     val_fraction: float, test_fraction: float) -> List[dict]:
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    image_col = None
    for c in ["preprocessed_image", "image", "nir_image", "image_path"]:
        if c in frame.columns:
            image_col = c
            break
    mask_col = None
    for c in ["mask", "mask_path", "label"]:
        if c in frame.columns:
            mask_col = c
            break
    group_col = None
    for c in ["person_id", "group", "subject_id", "patient_id"]:
        if c in frame.columns:
            group_col = c
            break

    if image_col is None or mask_col is None:
        raise ValueError(
            f"dataset.csv requires an image column and a mask column. Columns: {list(frame.columns)}"
        )

    records = []
    for idx, r in frame.iterrows():
        image_raw = str(r[image_col]).strip()
        mask_raw = str(r[mask_col]).strip()
        if not image_raw or not mask_raw:
            continue

        image_candidates = [image_raw]
        mask_candidates = [mask_raw]
        if Path(image_raw).parent == Path("."):
            image_candidates += [
                f"preprocessed_images/{image_raw}",
                f"nir_images/{image_raw}",
                f"images/{image_raw}",
            ]
        if Path(mask_raw).parent == Path("."):
            mask_candidates += [f"masks/{mask_raw}"]

        image_rel = find_existing(data_root, image_candidates)
        mask_rel = find_existing(data_root, mask_candidates)
        if image_rel is None or mask_rel is None:
            continue

        if group_col is not None and str(r[group_col]).strip():
            group = str(r[group_col]).strip()
        else:
            group = Path(image_rel).stem

        records.append(dict(image=image_rel, mask=mask_rel, group=group))

    if not records:
        raise ValueError("No valid image-mask pairs were found from dataset.csv")

    groups = sorted({r["group"] for r in records})
    if len(groups) < 3:
        raise ValueError("At least 3 groups are required for train/val/test split")
    rnd = random.Random(seed)
    rnd.shuffle(groups)

    nv = max(1, round(len(groups) * val_fraction))
    nt = max(1, round(len(groups) * test_fraction))
    if nv + nt >= len(groups):
        raise ValueError("Too few groups for requested val/test fractions")

    val_groups = set(groups[:nv])
    test_groups = set(groups[nv:nv + nt])
    for r in records:
        g = r["group"]
        r["split"] = "val" if g in val_groups else ("test" if g in test_groups else "train")
    return records


def auto_pair_dataset(data_root: Path, seed: int,
                      val_fraction: float, test_fraction: float) -> List[dict]:
    """Fallback if there is no usable dataset.csv.

    Pairs by filename stem. This is safe for file pairing but not necessarily for
    subject leakage. Prefer --reuse-splits or a dataset.csv with person_id.
    """
    image_dir = None
    for name in ["preprocessed_images", "nir_images", "images"]:
        p = data_root / name
        if p.is_dir():
            image_dir = p
            break
    mask_dir = data_root / "masks"
    if image_dir is None or not mask_dir.is_dir():
        raise FileNotFoundError(
            "Could not find image folder (preprocessed_images/nir_images/images) and masks folder"
        )

    images = {p.stem: p for p in image_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTS}
    masks = {p.stem: p for p in mask_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTS}
    common = sorted(set(images) & set(masks))
    if len(common) < 3:
        raise ValueError("Not enough paired image-mask files")

    rows = []
    for stem in common:
        rows.append(
            dict(
                image=images[stem].relative_to(data_root).as_posix(),
                mask=masks[stem].relative_to(data_root).as_posix(),
                group=stem,
            )
        )

    rnd = random.Random(seed)
    rnd.shuffle(rows)
    n = len(rows)
    nv = max(1, round(n * val_fraction))
    nt = max(1, round(n * test_fraction))
    for i, r in enumerate(rows):
        r["split"] = "val" if i < nv else ("test" if i < nv + nt else "train")
    print("WARNING: automatic file-level split is being used. If one person has multiple images, use person_id or --reuse-splits to avoid leakage.")
    return rows


def validate_rows(rows: List[dict], data_root: Path, verify_pixels: bool = True) -> Dict[str, np.ndarray]:
    if not rows:
        raise ValueError("Empty dataset")
    splits = {r["split"] for r in rows}
    if splits != {"train", "val", "test"}:
        raise ValueError(f"Expected train/val/test splits, found: {splits}")

    # Group leakage check.
    group_sets = {
        s: {r["group"] for r in rows if r["split"] == s}
        for s in ["train", "val", "test"]
    }
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = group_sets[a] & group_sets[b]
        if overlap:
            raise ValueError(f"Group leakage between {a}/{b}; examples: {list(overlap)[:5]}")

    seen_pairs = set()
    for r in rows:
        r["image"] = normalize_rel_path(r["image"])
        r["mask"] = normalize_rel_path(r["mask"])
        key = (r["image"], r["mask"])
        if key in seen_pairs:
            raise ValueError(f"Duplicate image-mask pair: {key}")
        seen_pairs.add(key)
        if not (data_root / r["image"]).is_file():
            raise FileNotFoundError(data_root / r["image"])
        if not (data_root / r["mask"]).is_file():
            raise FileNotFoundError(data_root / r["mask"])

    counts = {s: np.zeros(3, dtype=np.int64) for s in ["train", "val", "test"]}
    if verify_pixels:
        hashes = {}
        for r in tqdm(rows, desc="Dataset check"):
            with Image.open(data_root / r["image"]) as im:
                a = np.asarray(im.convert("L"))
            m = read_mask(data_root / r["mask"])
            if a.shape != m.shape:
                raise ValueError(f"Image/mask size mismatch: {r['image']} vs {r['mask']}")
            digest = hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()
            if digest in hashes and hashes[digest] != r["split"]:
                raise ValueError(f"Identical image content appears across splits: {r['image']}")
            hashes[digest] = r["split"]
            counts[r["split"]] += np.bincount(m.ravel(), minlength=3)
    else:
        for r in rows:
            m = read_mask(data_root / r["mask"])
            counts[r["split"]] += np.bincount(m.ravel(), minlength=3)

    for s in ["train", "val", "test"]:
        n_img = sum(r["split"] == s for r in rows)
        total = counts[s].sum()
        pct = counts[s] / total * 100 if total else np.zeros(3)
        print(
            f"{s:5s}: {n_img:4d} images | pixels={counts[s].tolist()} | "
            f"%=({pct[0]:.3f}, {pct[1]:.3f}, {pct[2]:.3f})"
        )
        if counts[s][2] == 0:
            raise ValueError(f"Split '{s}' contains no vein pixels")
    return counts


# -----------------------------------------------------------------------------
# Dataset and augmentation
# -----------------------------------------------------------------------------
class VeinDataset(Dataset):
    def __init__(self, root: Path, rows: List[dict], size: int, augmentation: bool = False):
        self.root = Path(root)
        self.rows = rows
        self.size = size
        self.augmentation = augmentation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        with Image.open(self.root / r["image"]) as im:
            image = im.convert("L").resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = Image.fromarray(read_mask(self.root / r["mask"]))
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)

        if self.augmentation:
            # Horizontal flip.
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
                mask = ImageOps.mirror(mask)

            # Small geometric perturbation: identical transform for image + mask.
            if random.random() < 0.5:
                angle = random.uniform(-10.0, 10.0)
                image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
                mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST, fill=0)

            # Mild photometric augmentation: image only.
            if random.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.90, 1.10))
            if random.random() < 0.5:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.90, 1.10))

        x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy() / 255.0).unsqueeze(0)
        y = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())
        return x, y, idx


def make_loader(root: Path, rows: List[dict], size: int, batch_size: int,
                num_workers: int, seed: int, training: bool) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    ds = VeinDataset(root, rows, size=size, augmentation=training)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
    )


# -----------------------------------------------------------------------------
# Model: MobileNetV2 + Attention U-Net decoder
# -----------------------------------------------------------------------------
class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 1, groups: int = 1):
        super().__init__(
            nn.Conv2d(cin, cout, k, padding=k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class SepConv(nn.Sequential):
    """Depthwise separable convolution for a lightweight decoder."""
    def __init__(self, cin: int, cout: int):
        super().__init__(
            ConvBNAct(cin, cin, 3, groups=cin),
            ConvBNAct(cin, cout, 1),
        )


class AttentionGate(nn.Module):
    """Additive attention gate for a skip connection.

    g: decoder/gating feature after channel reduction and upsampling
    x: encoder skip feature

    The gate learns a spatial coefficient psi in [0, 1] and returns x * psi.
    """
    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: Optional[int] = None):
        super().__init__()
        if inter_channels is None:
            inter_channels = max(8, min(gate_channels, skip_channels) // 2)

        self.gate_proj = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.skip_proj = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        alpha = self.psi(self.gate_proj(g) + self.skip_proj(x))
        return x * alpha


class AttentionUpBlock(nn.Module):
    def __init__(self, cin: int, skip: int, cout: int):
        super().__init__()
        self.reduce = ConvBNAct(cin, cout, 1)
        self.attention = AttentionGate(cout, skip)
        self.fuse = nn.Sequential(
            SepConv(cout + skip, cout),
            SepConv(cout, cout),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.reduce(x)
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        skip = self.attention(x, skip)
        return self.fuse(torch.cat([x, skip], dim=1))


class MobileAttentionUNetV2(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = mobilenet_v2(weights=weights)

        # Excludes the final 1280-channel classification convolution and classifier.
        self.encoder = nn.Sequential(*list(backbone.features.children())[:18])
        # MobileNetV2 feature stages: /2,/4,/8,/16,/32 with channels 16,24,32,96,320.
        self.skip_indices = (1, 3, 6, 13, 17)

        self.up = nn.ModuleList([
            AttentionUpBlock(320, 96, 128),
            AttentionUpBlock(128, 32, 64),
            AttentionUpBlock(64, 24, 32),
            AttentionUpBlock(32, 16, 24),
        ])

        # High-resolution grayscale detail branch. It also gets an attention gate.
        self.detail = ConvBNAct(1, 8, 3)
        self.refine = AttentionUpBlock(24, 8, 16)
        self.head = nn.Conv2d(16, 3, kernel_size=1)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, gray: torch.Tensor) -> torch.Tensor:
        # gray: [B,1,H,W] in [0,1]. Repeat to RGB because the pretrained encoder expects 3 channels.
        x = (gray.repeat(1, 3, 1, 1) - self.mean) / self.std
        skips = []
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i in self.skip_indices:
                skips.append(x)

        x = skips[-1]
        for up, skip in zip(self.up, reversed(skips[:-1])):
            x = up(x, skip)

        x = self.refine(x, self.detail(gray))
        return self.head(x)


# -----------------------------------------------------------------------------
# Losses
# -----------------------------------------------------------------------------
def weighted_ce_loss(logits: torch.Tensor, target: torch.Tensor, class_weights: Sequence[float]) -> torch.Tensor:
    weights = torch.tensor(class_weights, dtype=logits.dtype, device=logits.device)
    return F.cross_entropy(logits, target, weight=weights)


def focal_tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    beta: float,
    gamma: float,
    foreground_weights: Sequence[float],
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = logits.softmax(dim=1)
    truth = F.one_hot(target, num_classes=3).permute(0, 3, 1, 2).float()
    axes = (0, 2, 3)

    tp = (probs * truth).sum(axes)
    fp = (probs * (1.0 - truth)).sum(axes)
    fn = ((1.0 - probs) * truth).sum(axes)
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)

    # Foreground classes only: arm=1, vein=2.
    ft = (1.0 - tversky[1:]) ** gamma
    w = torch.tensor(foreground_weights, dtype=ft.dtype, device=ft.device)
    w = w / w.sum()
    return (ft * w).sum()


def soft_iou_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    foreground_weights: Sequence[float],
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = logits.softmax(dim=1)
    truth = F.one_hot(target, num_classes=3).permute(0, 3, 1, 2).float()
    axes = (0, 2, 3)

    intersection = (probs * truth).sum(axes)
    union = probs.sum(axes) + truth.sum(axes) - intersection
    iou = (intersection + eps) / (union + eps)

    loss = 1.0 - iou[1:]
    w = torch.tensor(foreground_weights, dtype=loss.dtype, device=loss.device)
    w = w / w.sum()
    return (loss * w).sum()


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor, cfg: dict):
    z = logits.float()
    ce = weighted_ce_loss(z, target, cfg["class_weights"])
    ft = focal_tversky_loss(
        z,
        target,
        alpha=cfg["tversky_alpha"],
        beta=cfg["tversky_beta"],
        gamma=cfg["tversky_gamma"],
        foreground_weights=cfg["foreground_weights"],
    )
    siou = soft_iou_loss(z, target, cfg["foreground_weights"])
    total = cfg["ce_weight"] * ce + cfg["tversky_weight"] * ft + cfg["iou_weight"] * siou
    return total, {"ce": ce.detach(), "focal_tversky": ft.detach(), "soft_iou": siou.detach()}


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
def confusion(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.bincount(
        (3 * target.reshape(-1) + pred.reshape(-1)).long(),
        minlength=9,
    ).reshape(3, 3)


def scores(cm) -> dict:
    cm = np.asarray(cm, dtype=np.float64)
    result = {}

    def div(a, b):
        return float(a / b) if b else None

    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        result[name] = dict(
            dice=div(2 * tp, 2 * tp + fp + fn),
            iou=div(tp, tp + fp + fn),
            precision=div(tp, tp + fp),
            recall=div(tp, tp + fn),
            tp=int(tp),
            fp=int(fp),
            fn=int(fn),
        )

    fg_dice = [result[c]["dice"] for c in ["arm", "vein"] if result[c]["dice"] is not None]
    fg_iou = [result[c]["iou"] for c in ["arm", "vein"] if result[c]["iou"] is not None]
    result["foreground_mean"] = {
        "dice": float(np.mean(fg_dice)) if fg_dice else None,
        "iou": float(np.mean(fg_iou)) if fg_iou else None,
    }
    return result


def fmt(v) -> str:
    return "None" if v is None else f"{v:.4f}"


# -----------------------------------------------------------------------------
# Training / evaluation
# -----------------------------------------------------------------------------
def freeze_encoder_batchnorm(model: nn.Module) -> None:
    for m in model.encoder.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def run_epoch(model, loader, device, cfg, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    if training and cfg["freeze_encoder_bn"]:
        freeze_encoder_batchnorm(model)

    cm = torch.zeros(3, 3, dtype=torch.int64, device=device)
    loss_sum = 0.0
    component_sums = {"ce": 0.0, "focal_tversky": 0.0, "soft_iou": 0.0}
    count = 0

    with torch.set_grad_enabled(training):
        for x, y, _ in tqdm(loader, desc="Train" if training else "Eval", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            use_amp = device.type == "cuda"
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss, parts = segmentation_loss(logits, y, cfg)

            if not torch.isfinite(loss):
                raise ValueError("Loss became NaN/Inf")

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()

            cm += confusion(logits.detach().argmax(1), y)
            bs = len(x)
            loss_sum += float(loss.detach().item()) * bs
            for k in component_sums:
                component_sums[k] += float(parts[k].item()) * bs
            count += bs

    if count == 0:
        raise ValueError("Empty DataLoader")

    avg_parts = {k: v / count for k, v in component_sums.items()}
    return loss_sum / count, scores(cm.cpu().numpy()), avg_parts


def evaluate_test(model, loader, device, cfg):
    model.eval()
    with torch.inference_mode():
        loss, sc, parts = run_epoch(model, loader, device, cfg, optimizer=None, scaler=None)
    return loss, sc, parts


def print_metrics(title: str, sc: dict) -> None:
    print(f"\n{title}")
    for name in CLASS_NAMES:
        m = sc[name]
        print(
            f"  {name:10s} Dice={fmt(m['dice'])}  IoU={fmt(m['iou'])}  "
            f"Precision={fmt(m['precision'])}  Recall={fmt(m['recall'])}"
        )
    print(
        f"  Foreground mean Dice={fmt(sc['foreground_mean']['dice'])} | "
        f"IoU={fmt(sc['foreground_mean']['iou'])}"
    )


# -----------------------------------------------------------------------------
# CLI / main
# -----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MobileNetV2 Attention U-Net for NIR vein segmentation")
    p.add_argument("--data-root", type=Path, default=Path("./final_dataset"))
    p.add_argument("--output", type=Path, default=Path("./runs/mobile_attention_v2"))
    p.add_argument("--reuse-splits", type=Path, default=None,
                   help="Existing splits.csv with image,mask,group,split columns")
    p.add_argument("--dataset-csv", type=Path, default=None,
                   help="Optional dataset.csv. Default: <data-root>/dataset.csv if present")

    p.add_argument("--size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=0,
                   help="0 is safest on Windows; increase to 2/4 if stable")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--test-fraction", type=float, default=0.15)

    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--scheduler-patience", type=int, default=4)
    p.add_argument("--scheduler-factor", type=float, default=0.5)
    p.add_argument("--min-lr", type=float, default=1e-6)

    p.add_argument("--class-weights", type=float, nargs=3, default=[0.20, 0.60, 2.20],
                   metavar=("BG", "ARM", "VEIN"))
    p.add_argument("--foreground-weights", type=float, nargs=2, default=[0.30, 0.70],
                   metavar=("ARM", "VEIN"))
    p.add_argument("--ce-weight", type=float, default=0.30)
    p.add_argument("--tversky-weight", type=float, default=0.50)
    p.add_argument("--iou-weight", type=float, default=0.20)
    p.add_argument("--tversky-alpha", type=float, default=0.40)
    p.add_argument("--tversky-beta", type=float, default=0.60)
    p.add_argument("--tversky-gamma", type=float, default=1.33)

    p.add_argument("--no-pretrained", action="store_true",
                   help="Do not use ImageNet-pretrained MobileNetV2 weights")
    p.add_argument("--no-freeze-encoder-bn", action="store_true",
                   help="Allow encoder BatchNorm running stats to update")
    p.add_argument("--resume", action="store_true",
                   help="Resume from <output>/last_model.pt")
    p.add_argument("--skip-dataset-hash-check", action="store_true",
                   help="Faster startup; skips duplicate-content hash check")
    return p


def main():
    args = build_parser().parse_args()
    if args.size % 32 != 0:
        raise ValueError("--size must be divisible by 32")
    if not math.isclose(args.ce_weight + args.tversky_weight + args.iou_weight, 1.0, rel_tol=0, abs_tol=1e-6):
        print("NOTE: loss weights do not sum to 1. This is allowed, but the total loss scale changes.")

    data_root = args.data_root.resolve()
    output_dir = args.output.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"data_root not found: {data_root}")

    seed_everything(args.seed)

    # Split selection priority: reused splits > dataset.csv > automatic pairing.
    if args.reuse_splits is not None:
        split_path = args.reuse_splits.resolve()
        print(f"Using existing split file: {split_path}")
        rows = load_reused_splits(split_path, data_root)
        split_source = str(split_path)
    else:
        csv_path = args.dataset_csv.resolve() if args.dataset_csv else (data_root / "dataset.csv")
        if csv_path.is_file():
            print(f"Creating person/group split from: {csv_path}")
            rows = load_dataset_csv(
                data_root,
                csv_path,
                args.seed,
                args.val_fraction,
                args.test_fraction,
            )
            split_source = str(csv_path)
        else:
            print("dataset.csv not found; pairing images and masks by filename stem.")
            rows = auto_pair_dataset(data_root, args.seed, args.val_fraction, args.test_fraction)
            split_source = "automatic-file-pairing"

    validate_rows(rows, data_root, verify_pixels=not args.skip_dataset_hash_check)

    cfg = {
        "architecture": "mobilenet_v2_attention_unet_v2",
        "data_root": str(data_root),
        "output": str(output_dir),
        "split_source": split_source,
        "size": args.size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "scheduler_patience": args.scheduler_patience,
        "scheduler_factor": args.scheduler_factor,
        "min_lr": args.min_lr,
        "class_weights": list(args.class_weights),
        "foreground_weights": list(args.foreground_weights),
        "ce_weight": args.ce_weight,
        "tversky_weight": args.tversky_weight,
        "iou_weight": args.iou_weight,
        "tversky_alpha": args.tversky_alpha,
        "tversky_beta": args.tversky_beta,
        "tversky_gamma": args.tversky_gamma,
        "pretrained": not args.no_pretrained,
        "freeze_encoder_bn": not args.no_freeze_encoder_bn,
        "augmentation": "hflip + rotation(±10°) + brightness/contrast(±10%)",
        "selection_metric": "validation vein IoU",
        "torch_version": torch.__version__,
    }

    best_path = output_dir / "best_model.pt"
    last_path = output_dir / "last_model.pt"
    history_path = output_dir / "training_history.csv"
    results_path = output_dir / "test_results.json"

    if output_dir.exists() and not args.resume:
        occupied = any(p.exists() for p in [best_path, last_path, output_dir / "config.json"])
        if occupied:
            raise FileExistsError(
                f"Output already contains an experiment: {output_dir}\n"
                "Use a new --output folder or add --resume."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", cfg)
    pd.DataFrame(rows)[["image", "mask", "group", "split"]].to_csv(output_dir / "splits.csv", index=False)

    subsets = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
    loaders = {
        s: make_loader(
            data_root,
            subsets[s],
            size=args.size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            training=(s == "train"),
        )
        for s in ["train", "val", "test"]
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA not found; training will be much slower on CPU.")

    model = MobileAttentionUNetV2(pretrained=(not args.no_pretrained and not args.resume)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.scheduler_factor,
        patience=args.scheduler_patience,
        min_lr=args.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch = 1
    best_iou = -1.0
    stale = 0
    history = []

    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {last_path}")
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        if "scheduler_state" in ck:
            scheduler.load_state_dict(ck["scheduler_state"])
        if "scaler_state" in ck and ck["scaler_state"] is not None:
            scaler.load_state_dict(ck["scaler_state"])
        start_epoch = ck["epoch"] + 1
        best_iou = ck["best_val_vein_iou"]
        stale = ck["stale"]
        history = ck.get("history", [])
        print(f"Resuming from epoch {start_epoch}; best val vein IoU={best_iou:.4f}")

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,} total | {n_trainable:,} trainable")
    print(
        "Loss = 0.30 WeightedCE + 0.50 FocalTversky + 0.20 SoftIoU "
        f"| class weights={cfg['class_weights']} | fg weights={cfg['foreground_weights']}"
    )
    print("Best checkpoint criterion: validation VEIN IoU")

    # Shape sanity check.
    model.eval()
    with torch.inference_mode():
        probe = model(torch.zeros(1, 1, args.size, args.size, device=device))
    if tuple(probe.shape) != (1, 3, args.size, args.size):
        raise RuntimeError(f"Unexpected model output shape: {tuple(probe.shape)}")
    del probe

    if stale < args.patience:
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.perf_counter()
            train_loss, tr, tr_parts = run_epoch(model, loaders["train"], device, cfg, optimizer, scaler)
            with torch.inference_mode():
                val_loss, va, va_parts = run_epoch(model, loaders["val"], device, cfg)

            vein_iou = va["vein"]["iou"]
            if vein_iou is None:
                raise ValueError("Validation vein IoU is undefined")

            # Reduce LR if validation vein IoU plateaus.
            scheduler.step(vein_iou)
            current_lr = optimizer.param_groups[0]["lr"]

            improved = vein_iou > best_iou
            if improved:
                best_iou = vein_iou
                stale = 0
            else:
                stale += 1

            entry = {
                "epoch": epoch,
                "seconds": round(time.perf_counter() - t0, 2),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": current_lr,
                "train_ce": tr_parts["ce"],
                "train_focal_tversky": tr_parts["focal_tversky"],
                "train_soft_iou": tr_parts["soft_iou"],
                "val_ce": va_parts["ce"],
                "val_focal_tversky": va_parts["focal_tversky"],
                "val_soft_iou": va_parts["soft_iou"],
            }
            for split_name, sc in [("train", tr), ("val", va)]:
                for metric in ["dice", "iou", "precision", "recall"]:
                    entry[f"{split_name}_vein_{metric}"] = sc["vein"][metric]
            history.append(entry)

            common_payload = {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "best_val_vein_iou": best_iou,
                "config": cfg,
                "split_rows": rows,
                "class_names": CLASS_NAMES,
            }
            if improved:
                atomic_save(common_payload, best_path)

            last_payload = dict(common_payload)
            last_payload.update(
                optimizer_state=optimizer.state_dict(),
                scheduler_state=scheduler.state_dict(),
                scaler_state=scaler.state_dict() if device.type == "cuda" else None,
                stale=stale,
                history=history,
            )
            atomic_save(last_payload, last_path)
            pd.DataFrame(history).to_csv(history_path, index=False)

            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"loss {train_loss:.4f}/{val_loss:.4f} | "
                f"VAL vein Dice={fmt(va['vein']['dice'])} IoU={fmt(vein_iou)} "
                f"P={fmt(va['vein']['precision'])} R={fmt(va['vein']['recall'])} | "
                f"lr={current_lr:.2e} | best IoU={best_iou:.4f} | stale={stale}/{args.patience}"
            )

            if stale >= args.patience:
                print("Early stopping.")
                break
    else:
        print("This run had already reached early stopping; skipping further training.")

    if not best_path.is_file():
        raise FileNotFoundError("best_model.pt was not created")

    # Final test: only the best validation-IoU checkpoint is evaluated.
    best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model_state"])
    model.to(device)
    test_loss, test_sc, test_parts = evaluate_test(model, loaders["test"], device, cfg)
    print_metrics("TEST RESULT (held-out test split)", test_sc)

    test_payload = {
        "checkpoint": str(best_path),
        "best_epoch": best_ck["epoch"],
        "best_val_vein_iou": best_ck["best_val_vein_iou"],
        "test_loss": test_loss,
        "loss_components": test_parts,
        "metrics": test_sc,
        "parameters_total": n_params,
        "parameters_trainable": n_trainable,
    }
    write_json(results_path, test_payload)

    print(f"\nResults folder: {output_dir}")
    print(f"Best model: {best_path}")
    print(f"Test metrics: {results_path}")


if __name__ == "__main__":
    # Required/recommended on Windows when DataLoader workers are used.
    main()
