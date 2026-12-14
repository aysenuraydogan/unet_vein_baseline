r"""Attention U-Net v2 for NIR vein segmentation (0=background, 1=arm, 2=vein).

Additions over v1 (each can be switched on/off from the command line, for ablation):
  * Convolution blocks with BatchNorm/GroupNorm (--norm), bottleneck dropout
  * ImageNet-pretrained encoder option: --arch smp_unet --encoder resnet34
  * Random scaled crop + brightness/gamma/blur/noise augmentations
  * Optional clDice (thin vein connectivity), EMA, cosine LR + warmup
  * TTA, vein probability threshold and small component cleanup (tuned on VAL)
  * Per-image mean Dice/IoU report

Example (use the same split for a fair comparison):
    python attention_unet_v2.py --data-root ".\damar_data\final_dataset" \
        --allow-unpaired --deduplicate --exclude-conflicts \
        --reuse-splits ".\damar_data\runs\attention_unet_tversky\splits.csv" \
        --norm bn --scale-min 0.5 --brightness-jitter 0.15 --gamma-jitter 0.2 \
        --blur-prob 0.2 --noise-std 0.02 --scheduler cosine --warmup-epochs 3 \
        --ema 0.99 --epochs 120 --patience 25 --tta --tune-postprocess \
        --output ".\damar_data\runs\v2_bn_aug"
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# If you use VS Code's Run Python File, this path is the ONLY thing you need to change.

DATA_ROOT = r"C:\Users\aysen\Desktop\data_set\final_dataset"

CLASS_NAMES = ["background", "arm", "vein"]

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")


def matching_key(path):
    # Matching names: abc.png/abc.png or abc_image.png/abc_mask.png.
    # If two files map to the same key, raise an error instead of silently picking one.
    return re.sub(r"(?:[_-](?:image|img|mask|label|seg|preprocessed|nir))+$",
                  "", Path(path).stem.lower())


def index_files(folder):
    if not folder.is_dir():
        raise ValueError(f"Folder not found: {folder}")
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = matching_key(path)
            if key in result:
                raise ValueError(f"Duplicate matching key: {result[key]} and {path}. "
                                 "File names must be unique.")
            result[key] = path
    if not result:
        raise ValueError(f"Image file not found: {folder}")
    return result


def read_mask(path):
    # Converting palette ('P') PNGs to RGB would destroy the CLASS IDs.
    with Image.open(path) as im:
        mask = np.asarray(im)
    if mask.ndim != 2:
        raise ValueError(f"Mask must be single-channel with class IDs: {path}; "
                         f"shape={mask.shape}. RGB colors are not guessed automatically.")
    values = np.unique(mask)
    if not np.isin(values, [0, 1, 2]).all():
        raise ValueError(f"Mask {path}: degerler={values.tolist()[:20]}. "
                         "This code expects 0=background, 1=arm, 2=vein. "
                         "Do not convert a 0/255 mask with /255; check the label layout first.")
    return mask.astype(np.uint8)


def collect_pairs(root, image_folder, mask_folder, groups_csv, allow_unpaired=False,
                  deduplicate=False, exclude_conflicts=False):
    images = index_files(root / image_folder)
    masks = index_files(root / mask_folder)
    missing = sorted(set(images) - set(masks))
    extra = sorted(set(masks) - set(images))
    unmatched = ([{"image": images[k].relative_to(root).as_posix(), "mask": "",
                   "reason": "no_matching_mask"} for k in missing] +
                 [{"image": "", "mask": masks[k].relative_to(root).as_posix(),
                   "reason": "no_matching_image"} for k in extra])
    if (missing or extra) and not allow_unpaired:
        raise ValueError(f"Not all files are matched. Without mask={len(missing)} "
                         f"ornek={missing[:5]}; without image={len(extra)} ornek={extra[:5]}. "
                         "Check the names. To continue with matched pairs only, "
                         "use --allow-unpaired; skipped files are reported.")
    if missing or extra:
        print(f"WARNING: {len(missing)} files without a mask and {len(extra)} files without an image are "
              "excluded from training. Original files are not deleted.")
    images = {k: p for k, p in images.items() if k in masks}
    if len(images) < 3:
        raise ValueError("At least 3 matched image-mask pairs are required.")
    groups = {}
    if groups_csv:
        with Path(groups_csv).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"image", "group"}.issubset(reader.fieldnames or []):
                raise ValueError("groups CSV headers must be image,group.")
            for row in reader:
                key = matching_key(row["image"])
                group = row["group"].strip()
                if not group or key in groups:
                    raise ValueError(f"Empty/duplicate group row: {row}")
                groups[key] = group
        if set(images) - set(groups):
            raise ValueError("groups CSV must contain the person/session ID of every image.")
    pairs, counts, no_vein, hashes = [], np.zeros(3, dtype=np.int64), 0, {}
    duplicates = []
    seen_members, conflict_digests = {}, set()
    for key, image_path in tqdm(images.items(), desc="Data check"):
        mask_path = masks[key]
        mask = read_mask(mask_path)
        with Image.open(image_path) as im:
            if im.mode in {"I", "F"} or im.mode.startswith("I;16"):
                raise ValueError(f"Non-8-bit NIR image: {image_path}. "
                                 "Normalize it to the 0..255 range in a controlled way first.")
            gray = np.asarray(im.convert("L"))
            if im.size != (mask.shape[1], mask.shape[0]):
                raise ValueError(f"Size mismatch: {image_path}, {mask_path}")
        # Keep differently named copies of the same pixel data from leaking across splits.
        digest = hashlib.sha256(str(gray.shape).encode() + gray.tobytes()).hexdigest()
        seen_members.setdefault(digest, []).append({
            "image": image_path.relative_to(root).as_posix(),
            "mask": mask_path.relative_to(root).as_posix(),
            "reason": "identical_image_conflicting_masks"})
        if digest in conflict_digests:
            continue
        if digest in hashes:
            kept_image, kept_mask, kept_group = hashes[digest]
            if not np.array_equal(mask, read_mask(kept_mask)):
                if exclude_conflicts:
                    conflict_digests.add(digest)
                    continue
                raise ValueError(f"Copies of the same image have DIFFERENT MASKS: {kept_image} and "
                                 f"{image_path}. Review the labels, or to exclude all "
                                 "copies of this image, add --exclude-conflicts.")
            if groups_csv and groups[key] != kept_group:
                raise ValueError(f"Copies of the same image have different person IDs: {kept_image} and "
                                 f"{image_path}. Check the groups CSV mapping.")
            if not deduplicate:
                raise ValueError(f"Duplicate image and mask pair: {kept_image} and {image_path}. "
                                 "To use a single copy without deleting files, add --deduplicate.")
            duplicates.append({"kept_image": kept_image.relative_to(root).as_posix(),
                               "skipped_image": image_path.relative_to(root).as_posix(),
                               "skipped_mask": mask_path.relative_to(root).as_posix(),
                               "reason": "identical_grayscale_image_and_mask"})
            continue
        hashes[digest] = (image_path, mask_path, groups.get(key, key))
        counts += np.bincount(mask.ravel(), minlength=3)
        no_vein += int(not np.any(mask == 2))
        pairs.append({"image": image_path.relative_to(root).as_posix(),
                      "mask": mask_path.relative_to(root).as_posix(),
                      "group": groups.get(key, key)})
    conflicts = [row for digest in sorted(conflict_digests) for row in seen_members[digest]]
    if conflicts:
        excluded_images = {row["image"] for row in conflicts}
        pairs = [row for row in pairs if row["image"] not in excluded_images]
        duplicates = [row for row in duplicates if row["kept_image"] not in excluded_images]
        counts, no_vein = np.zeros(3, dtype=np.int64), 0
        for row in pairs:
            mask = read_mask(root / row["mask"])
            counts += np.bincount(mask.ravel(), minlength=3)
            no_vein += int(not np.any(mask == 2))
        print(f"WARNING: {len(conflicts)} files with conflicting labels ({len(conflict_digests)} "
              "same-image groups) fully excluded; no files were deleted.")
    if len(pairs) < 3:
        raise ValueError("At least 3 independent image-mask pairs are required after filtering.")
    if not counts[2]:
        raise ValueError("No mask contains 2=vein; check the class codes.")
    report = {"pairs": len(pairs), "images_without_vein": no_vein,
              "class_pixel_counts": dict(zip(CLASS_NAMES, counts.tolist())),
              "class_percent": dict(zip(CLASS_NAMES, (100 * counts / counts.sum()).tolist())),
              "split_unit": "group" if groups_csv else "image",
              "unmatched_images": len(missing), "unmatched_masks": len(extra),
              "unmatched_files": unmatched, "duplicate_pairs_skipped": len(duplicates),
              "duplicate_files": duplicates, "conflicting_files_excluded": len(conflicts),
              "conflict_files": conflicts}
    if duplicates:
        print(f"WARNING: {len(duplicates)} duplicate image-mask copies (before splitting) were "
              "excluded. No files were deleted.")
    return pairs, report


def split_pairs(pairs, val_fraction, test_fraction, seed):
    groups = sorted({p["group"] for p in pairs})
    if len(groups) < 3:
        raise ValueError("Train/val/test needs at least 3 separate images/groups.")
    random.Random(seed).shuffle(groups)
    n_val = max(1, round(len(groups) * val_fraction))
    n_test = max(1, round(len(groups) * test_fraction))
    if n_val + n_test >= len(groups):
        raise ValueError("No training group is left with these fractions; check the data/fractions.")
    val, test = set(groups[:n_val]), set(groups[n_val:n_val + n_test])
    rows = []
    for p in pairs:
        split = "val" if p["group"] in val else "test" if p["group"] in test else "train"
        rows.append({**p, "split": split})
    return rows


def load_reused_splits(csv_path, pairs):
    """Reuse exactly the train/val/test assignment from a previous splits.csv."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise ValueError(f"Reuse split file not found: {csv_path}")
    valid_pairs = {
        (p["image"], p["mask"]): p
        for p in pairs
    }
    rows = []
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"image", "mask", "group", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Reuse splits CSV columns must be {sorted(required)}: {csv_path}"
            )
        for row in reader:
            split = row["split"].strip().lower()
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Invalid split value: {row}")
            key = (row["image"], row["mask"])
            if key not in valid_pairs:
                raise ValueError(
                    "An image/mask in the reused split does not match the current filtered data: "
                    f"{row['image']} | {row['mask']}"
                )
            rows.append({
                "image": row["image"],
                "mask": row["mask"],
                "group": row["group"],
                "split": split,
            })
    if not rows:
        raise ValueError("Reuse splits CSV is empty.")
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    if min(counts.values()) < 1:
        raise ValueError(f"Reuse split must contain all of train/val/test: {counts}")
    print(f"Reusing split: {csv_path}")
    print(f"  train={counts['train']} val={counts['val']} test={counts['test']}")
    return rows



# =============================================================================
# v2: data augmentation, normalized models, pretrained encoder, clDice,
#     EMA, cosine LR, TTA, vein threshold + small component cleanup (tuned on val)
# =============================================================================

def seed_worker(worker_id):
    # With workers>0, give each worker different but reproducible randomness.
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def to_square(img, fill=0):
    """Place on a square canvas without changing the aspect ratio (no squashing)."""
    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    canvas = Image.new(img.mode, (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


class VeinDataset(Dataset):
    def __init__(self, root, rows, size, augment=False, aug=None, keep_aspect=False):
        self.root = root
        self.rows = rows
        self.size = size
        self.augment = augment
        self.keep_aspect = keep_aspect
        self.aug = aug or {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        a = self.aug
        with Image.open(self.root / row["image"]) as im:
            image = im.convert("L")
            image.load()
        mask = Image.fromarray(read_mask(self.root / row["mask"]))

        # 1) Random scaled crop: zooms in at the original resolution;
        #    the most effective augmentation for keeping thin veins from vanishing at 512.
        if (self.augment and a.get("scale_min", 1.0) < 1.0
                and random.random() < a.get("crop_prob", 0.5)):
            w, h = image.size
            f = math.sqrt(random.uniform(a["scale_min"], 1.0))
            cw, ch = max(16, int(w * f)), max(16, int(h * f))
            x0, y0 = random.randint(0, w - cw), random.randint(0, h - ch)
            box = (x0, y0, x0 + cw, y0 + ch)
            image, mask = image.crop(box), mask.crop(box)

        if self.keep_aspect:
            image, mask = to_square(image, 0), to_square(mask, 0)
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)

        if self.augment:
            if random.random() < a.get("hflip_prob", 0.5):
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            if random.random() < a.get("vflip_prob", 0.0):
                image, mask = ImageOps.flip(image), ImageOps.flip(mask)
            if a.get("rotation_deg", 0) > 0:
                angle = random.uniform(-a["rotation_deg"], a["rotation_deg"])
                image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
                mask = mask.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
            # Photometric augmentations apply to the image only (NIR lighting/camera variation).
            cj = a.get("contrast_jitter", 0)
            if cj > 0:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(1 - cj, 1 + cj))
            bj = a.get("brightness_jitter", 0)
            if bj > 0:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(1 - bj, 1 + bj))
            if random.random() < a.get("blur_prob", 0):
                image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))

        arr = np.asarray(image, dtype=np.float32) / 255.0
        if self.augment:
            gj = a.get("gamma_jitter", 0)
            if gj > 0:
                arr = np.power(arr, random.uniform(1 - gj, 1 + gj))
            ns = a.get("noise_std", 0)
            if ns > 0 and random.random() < 0.5:
                arr = arr + np.random.normal(0, random.uniform(0, ns), arr.shape).astype(np.float32)
            arr = np.clip(arr, 0.0, 1.0)

        x = torch.from_numpy(arr.copy()).unsqueeze(0)
        y = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())
        return x, y, idx


# ------------------------------------------------------------------ modeller

def norm2d(kind, ch):
    if kind == "bn":
        return nn.BatchNorm2d(ch)
    if kind == "gn":
        return nn.GroupNorm(8 if ch % 8 == 0 else 1, ch)
    return nn.Identity()


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, norm="bn", dropout=0.0):
        super().__init__()
        bias = norm == "none"
        layers = [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=bias),
                  norm2d(norm, out_channels), nn.ReLU(inplace=True),
                  nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=bias),
                  norm2d(norm, out_channels), nn.ReLU(inplace=True)]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class AttentionGate(nn.Module):
    def __init__(self, gate_channels, skip_channels, inter_channels, norm="bn"):
        super().__init__()
        self.gate_conv = nn.Sequential(nn.Conv2d(gate_channels, inter_channels, 1),
                                       norm2d(norm, inter_channels))
        self.skip_conv = nn.Sequential(nn.Conv2d(skip_channels, inter_channels, 1),
                                       norm2d(norm, inter_channels))
        self.psi = nn.Sequential(nn.Conv2d(inter_channels, 1, 1), norm2d(norm, 1),
                                 nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        return x * self.psi(self.relu(self.gate_conv(g) + self.skip_conv(x)))


class AttentionUNet(nn.Module):
    """attention=False gives a plain U-Net. Dropout is applied only at the bottleneck."""

    def __init__(self, base=64, norm="bn", dropout=0.0, attention=True):
        super().__init__()
        widths = [base * 2**i for i in range(5)]
        self.encoder = nn.ModuleList(
            [DoubleConv(1, widths[0], norm)] +
            [DoubleConv(widths[i - 1], widths[i], norm, dropout if i == 4 else 0.0)
             for i in range(1, 5)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(widths[i], widths[i - 1], 2, stride=2)
                                 for i in range(4, 0, -1)])
        self.attention = nn.ModuleList([
            AttentionGate(widths[i - 1], widths[i - 1], widths[i - 1] // 2, norm)
            if attention else nn.Identity() for i in range(4, 0, -1)])
        self.use_attention = attention
        self.decoder = nn.ModuleList([DoubleConv(widths[i], widths[i - 1], norm)
                                      for i in range(4, 0, -1)])
        self.head = nn.Conv2d(base, 3, 1)

    def forward(self, x):
        skips = []
        for block in self.encoder[:-1]:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoder[-1](x)
        for up, att, block, skip in zip(self.up, self.attention, self.decoder, reversed(skips)):
            x = up(x)
            if self.use_attention:
                skip = att(g=x, x=skip)
            x = block(torch.cat([skip, x], dim=1))
        return self.head(x)


class InputNorm(nn.Module):
    """Input standardization for an ImageNet-pretrained encoder (grayscale channel)."""

    def __init__(self, model, mean=0.449, std=0.226):
        super().__init__()
        self.model, self.mean, self.std = model, mean, std

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def build_model(args, pretrained=True):
    if args.arch in ("attention_unet", "unet"):
        return AttentionUNet(args.base_channels, args.norm, args.dropout,
                             attention=args.arch == "attention_unet")
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise SystemExit("for smp architectures: pip install segmentation-models-pytorch") from exc
    cls = {"smp_unet": smp.Unet, "smp_unetpp": smp.UnetPlusPlus}[args.arch]
    weights = None if (args.encoder_weights == "none" or not pretrained) else args.encoder_weights
    model = cls(encoder_name=args.encoder, encoder_weights=weights, in_channels=1,
                classes=3, decoder_attention_type="scse" if args.scse else None)
    return InputNorm(model)


# ------------------------------------------------------------------ loss

def soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), 1, (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), 1, (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, 3, 1, 1)


def soft_skel(img, iters):
    skel = F.relu(img - soft_dilate(soft_erode(img)))
    for _ in range(iters):
        img = soft_erode(img)
        delta = F.relu(img - soft_dilate(soft_erode(img)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(p, y, iters=10, eps=1e-6):
    """Shit et al. 2021: penalizes broken connectivity (disconnected veins) in thin/tubular structures."""
    sp, sy = soft_skel(p, iters), soft_skel(y, iters)
    tprec = ((sp * y).sum() + eps) / (sp.sum() + eps)
    tsens = ((sy * p).sum() + eps) / (sy.sum() + eps)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


def segmentation_loss(logits, target, ce_weights=None, ce_weight=0.30, tversky_weight=0.50,
                      iou_weight=0.20, tversky_alpha=0.40, tversky_beta=0.60,
                      tversky_gamma=1.33, arm_weight=0.30, vein_weight=0.70,
                      cldice_weight=0.0, cldice_iters=10):
    """Weighted CE + Focal Tversky + Soft IoU (+ optional vein clDice)."""
    logits = logits.float()
    probs = logits.softmax(dim=1)
    labels = F.one_hot(target, num_classes=3).permute(0, 3, 1, 2).float()
    dims, eps = (0, 2, 3), 1e-6
    ce = F.cross_entropy(logits, target, weight=ce_weights)
    p, y = probs[:, 1:], labels[:, 1:]
    tp = (p * y).sum(dims)
    fp = (p * (1.0 - y)).sum(dims)
    fn = ((1.0 - p) * y).sum(dims)
    fg = torch.tensor([arm_weight, vein_weight], device=logits.device, dtype=probs.dtype)
    fg = fg / fg.sum()
    tversky = (tp + eps) / (tp + tversky_alpha * fp + tversky_beta * fn + eps)
    focal_tversky = ((1.0 - tversky).pow(tversky_gamma) * fg).sum()
    soft_iou = (tp + eps) / (tp + fp + fn + eps)
    total = (ce_weight * ce + tversky_weight * focal_tversky
             + iou_weight * ((1.0 - soft_iou) * fg).sum())
    if cldice_weight > 0:
        total = total + cldice_weight * soft_cldice_loss(probs[:, 2:3], labels[:, 2:3],
                                                         cldice_iters)
    return total


# ------------------------------------------------------------------ metrics

def confusion_matrix(pred, target):
    pred = pred.to(target.device)
    return torch.bincount((3 * target.reshape(-1) + pred.reshape(-1)),
                          minlength=9).reshape(3, 3).cpu()


def scores_from_confusion(cm):
    cm = np.asarray(cm, dtype=np.float64)
    result = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp, fn = cm[:, i].sum() - tp, cm[i, :].sum() - tp
        dice_den, iou_den = 2 * tp + fp + fn, tp + fp + fn
        precision_den, recall_den = tp + fp, tp + fn
        result[name] = {"dice": float(2 * tp / dice_den) if dice_den else None,
                        "iou": float(tp / iou_den) if iou_den else None,
                        "precision": float(tp / precision_den) if precision_den else None,
                        "recall": float(tp / recall_den) if recall_den else None,
                        "tp": int(tp), "fp": int(fp), "fn": int(fn)}
    for metric in ("dice", "iou", "precision", "recall"):
        values = [result[c][metric] for c in CLASS_NAMES[1:] if result[c][metric] is not None]
        result[f"foreground_mean_{metric}"] = float(np.mean(values)) if values else None
    return result


def fmt(value):
    return "N/A" if value is None else f"{value:.4f}"


# ------------------------------------------------------------------ EMA

class ModelEMA:
    """Exponential moving average of the weights: more stable validation on small datasets."""

    def __init__(self, model, decay):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def run_epoch(model, loader, device, loss_kwargs, optimizer=None, scaler=None,
              grad_clip=0.0, ema=None):
    training = optimizer is not None
    model.train(training)
    cm, loss_sum, count = torch.zeros(3, 3, dtype=torch.int64), 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y, _ in tqdm(loader, desc="Train" if training else "Val", leave=False):
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
            loss = segmentation_loss(logits, y, **loss_kwargs)
            if not torch.isfinite(loss):
                raise ValueError("Loss became NaN/Inf; check the data and the learning rate.")
            if training:
                scaler.scale(loss).backward()
                if grad_clip and grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(model)
            cm += confusion_matrix(logits.detach().argmax(1), y)
            loss_sum += loss.item() * len(x)
            count += len(x)
    return loss_sum / count, scores_from_confusion(cm.numpy())


# ------------------------------------------------------------------ inference

@torch.no_grad()
def predict_probs(model, x, tta=False):
    with torch.autocast(device_type=x.device.type, enabled=x.device.type == "cuda"):
        probs = model(x).float().softmax(1)
        if tta:  # horizontal flip TTA: flip the prediction back and average
            probs = 0.5 * (probs + model(torch.flip(x, [3])).float().softmax(1).flip(3))
    return probs


def final_prediction(probs, vein_thr=None, min_area=0):
    """probs: [B,3,H,W] CPU tensor. vein_thr=None -> plain argmax."""
    if vein_thr is None:
        pred = probs.argmax(1)
    else:
        pred = probs[:, :2].argmax(1)
        pred[probs[:, 2] >= vein_thr] = 2
    if min_area and min_area > 0:
        from scipy import ndimage
        fallback = probs[:, :2].argmax(1).numpy()
        out = pred.numpy().copy()
        for b in range(out.shape[0]):
            lab, n = ndimage.label(out[b] == 2, structure=np.ones((3, 3)))
            if n:
                sizes = np.bincount(lab.ravel())
                small = sizes < min_area
                small[0] = False
                kill = small[lab]
                out[b][kill] = fallback[b][kill]
        pred = torch.from_numpy(out)
    return pred


def scipy_available():
    try:
        import scipy.ndimage  # noqa: F401
        return True
    except ImportError:
        return False


def tune_postprocess(model, loader, device, tta, thresholds, areas, output):
    """Vein probability threshold + minimum component area are tuned on validation (test is never touched)."""
    if any(a > 0 for a in areas) and not scipy_available():
        print("WARNING: scipy not found; skipping small component cleanup (pip install scipy).")
        areas = [0]
    model.eval()
    cache = []
    for x, y, _ in tqdm(loader, desc="Val probabilities"):
        probs = predict_probs(model, x.to(device), tta).cpu().half()
        for j in range(len(x)):
            cache.append((probs[j], y[j]))
    rows, best = [], None
    for thr in thresholds:
        for area in areas:
            cm = torch.zeros(3, 3, dtype=torch.int64)
            for probs, y in cache:
                cm += confusion_matrix(final_prediction(probs.float()[None], thr, area)[0], y)
            s = scores_from_confusion(cm.numpy())["vein"]
            rows.append({"vein_threshold": "argmax" if thr is None else thr,
                         "min_vein_area": area, "val_vein_iou": s["iou"],
                         "val_vein_dice": s["dice"], "val_vein_precision": s["precision"],
                         "val_vein_recall": s["recall"]})
            if s["iou"] is not None and (best is None or s["iou"] > best["val_vein_iou"]):
                best = {"vein_threshold": thr, "min_vein_area": area, "val_vein_iou": s["iou"]}
    write_csv(output / "postprocess_search.csv", rows, list(rows[0]))
    print(f"Post-processing chosen on val: threshold={best['vein_threshold'] or 'argmax'}, "
          f"min area={best['min_vein_area']} px, val vein IoU={best['val_vein_iou']:.4f}")
    return best


def plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, metric in zip(axes.flat, ["loss", "vein_dice", "vein_precision",
                                      "vein_recall", "vein_iou"]):
        for split in ["train", "val"]:
            ax.plot([r["epoch"] for r in history], [r[f"{split}_{metric}"] for r in history],
                    label=split)
        ax.set(xlabel="Epoch", title=metric)
        ax.legend()
        ax.grid(alpha=0.25)
    axes.flat[-1].plot([r["epoch"] for r in history], [r["lr"] for r in history])
    axes.flat[-1].set(xlabel="Epoch", title="learning rate", yscale="log")
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=150)
    plt.close(fig)


def evaluate_test(model, loader, device, output, previews, loss_kwargs,
                  tta=False, vein_thr=None, min_area=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    colors = ListedColormap(["black", "#aaaaaa", "#ff4444"])
    pred_folder = output / "test_predictions"
    pred_folder.mkdir(exist_ok=True)
    cm, per_image, total_loss, count = torch.zeros(3, 3, dtype=torch.int64), [], 0.0, 0
    model.eval()
    with torch.inference_mode():
        for x, y, indices in tqdm(loader, desc="Test"):
            xd = x.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(xd)
            total_loss += segmentation_loss(logits, y.to(device), **loss_kwargs).item() * len(x)
            probs = predict_probs(model, xd, tta).cpu()
            pred = final_prediction(probs, vein_thr, min_area)
            for j, idx in enumerate(indices.tolist()):
                sample_cm = confusion_matrix(pred[j], y[j])
                cm += sample_cm
                metrics = scores_from_confusion(sample_cm.numpy())
                row = loader.dataset.rows[idx]
                per_image.append({"image": row["image"], **{
                    f"{c}_{m}": metrics[c][m] for c in CLASS_NAMES
                    for m in ("dice", "precision", "recall", "iou")}})
                name = f"{idx:05d}_{Path(row['image']).stem}"
                Image.fromarray(pred[j].numpy().astype(np.uint8)).save(
                    pred_folder / f"{name}_mask.png")
                if count < previews:
                    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
                    gray = x[j, 0].numpy()
                    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=1)
                    axes[1].imshow(y[j], cmap=colors, vmin=0, vmax=2)
                    axes[2].imshow(pred[j], cmap=colors, vmin=0, vmax=2)
                    axes[3].imshow(gray, cmap="gray", vmin=0, vmax=1)
                    axes[3].imshow(np.ma.masked_where(pred[j].numpy() != 2, pred[j].numpy()),
                                   cmap=colors, vmin=0, vmax=2, alpha=0.6)
                    for ax, title in zip(axes, ["Input", "Ground truth", "Prediction",
                                                "Vein overlay"]):
                        ax.set_title(title)
                        ax.axis("off")
                    fig.suptitle(f"Vein Dice={fmt(metrics['vein']['dice'])} | "
                                 f"Precision={fmt(metrics['vein']['precision'])} | "
                                 f"Recall={fmt(metrics['vein']['recall'])} | "
                                 f"IoU={fmt(metrics['vein']['iou'])}")
                    fig.tight_layout()
                    fig.savefig(pred_folder / f"{name}_preview.png", dpi=130)
                    plt.close(fig)
                count += 1
    metrics = scores_from_confusion(cm.numpy())

    def per_image_mean(key):
        vals = [r[key] for r in per_image if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    metrics.update({"test_images": count, "loss": total_loss / count,
                    "per_image_mean_vein_dice": per_image_mean("vein_dice"),
                    "per_image_mean_vein_iou": per_image_mean("vein_iou"),
                    "confusion_matrix_rows_true_columns_pred": cm.tolist(),
                    "aggregation": "global pixel counts across all test images "
                                   "(+ per_image_mean_* = per-image average)",
                    "resolution": loader.dataset.size, "tta_hflip": tta,
                    "vein_threshold": vein_thr, "min_vein_area": min_area,
                    "undefined_metric_policy": "null when that metric's denominator is zero"})
    write_json(output / "test_metrics.json", metrics)
    write_csv(output / "test_per_image.csv", per_image, list(per_image[0]))
    print("\nTEST RESULT (held-out test data)")
    for c in CLASS_NAMES:
        print(f"  {c:12s} Dice={fmt(metrics[c]['dice'])}  "
              f"Precision={fmt(metrics[c]['precision'])}  "
              f"Recall={fmt(metrics[c]['recall'])}  IoU={fmt(metrics[c]['iou'])}")
    print(f"  Per-image mean vein Dice={fmt(metrics['per_image_mean_vein_dice'])} "
          f"IoU={fmt(metrics['per_image_mean_vein_iou'])}")
    print(f"Results: {output}")


def make_scheduler(optimizer, args):
    if args.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=args.lr_factor,
            patience=args.lr_patience, min_lr=args.min_lr)
    warm, total, floor = args.warmup_epochs, args.epochs, args.min_lr / args.lr

    def lr_lambda(e):  # e = number of completed epochs
        if e < warm:
            return (e + 1) / warm
        t = (e - warm) / max(1, total - warm)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ------------------------------------------------------------------ main

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--image-folder", default="preprocessed_images")
    parser.add_argument("--mask-folder", default="masks")
    parser.add_argument("--output", default="runs/attention_unet_v2")
    parser.add_argument("--groups-csv", help="person/session file with image,group columns")
    parser.add_argument("--allow-unpaired", action="store_true")
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument("--exclude-conflicts", action="store_true")
    parser.add_argument("--reuse-splits",
                        help="Reuse a previous splits.csv exactly (fair comparison between experiments)")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--keep-aspect", action="store_true",
                        help="Pad to a square instead of squashing the image")
    # model
    parser.add_argument("--arch", default="attention_unet",
                        choices=["attention_unet", "unet", "smp_unet", "smp_unetpp"])
    parser.add_argument("--norm", default="bn", choices=["bn", "gn", "none"],
                        help="Use none for a model identical to the old code")
    parser.add_argument("--dropout", type=float, default=0.0, help="Bottleneck Dropout2d")
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--encoder", default="resnet34", help="smp encoder name")
    parser.add_argument("--encoder-weights", default="imagenet", help="imagenet or none")
    parser.add_argument("--scse", action="store_true", help="scSE attention in the smp decoder")
    # training
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", default="plateau", choices=["plateau", "cosine"])
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema", type=float, default=0.0, help="EMA decay (e.g. 0.99); 0=off")
    # loss
    parser.add_argument("--ce-weight", type=float, default=0.30)
    parser.add_argument("--tversky-weight", type=float, default=0.50)
    parser.add_argument("--iou-weight", type=float, default=0.20)
    parser.add_argument("--tversky-alpha", type=float, default=0.40)
    parser.add_argument("--tversky-beta", type=float, default=0.60)
    parser.add_argument("--tversky-gamma", type=float, default=1.33)
    parser.add_argument("--ce-bg", type=float, default=0.20)
    parser.add_argument("--ce-arm", type=float, default=0.60)
    parser.add_argument("--ce-vein", type=float, default=2.20)
    parser.add_argument("--arm-loss-weight", type=float, default=0.30)
    parser.add_argument("--vein-loss-weight", type=float, default=0.70)
    parser.add_argument("--cldice-weight", type=float, default=0.0,
                        help="Vein clDice weight (ADDED to the total; e.g. 0.2)")
    parser.add_argument("--cldice-iters", type=int, default=10)
    # augmentation
    parser.add_argument("--hflip-prob", type=float, default=0.50)
    parser.add_argument("--vflip-prob", type=float, default=0.0)
    parser.add_argument("--rotation-deg", type=float, default=10.0)
    parser.add_argument("--contrast-jitter", type=float, default=0.10)
    parser.add_argument("--brightness-jitter", type=float, default=0.0)
    parser.add_argument("--gamma-jitter", type=float, default=0.0)
    parser.add_argument("--blur-prob", type=float, default=0.0)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--scale-min", type=float, default=1.0,
                        help="Lower bound of the random crop area fraction (e.g. 0.5); 1=off")
    parser.add_argument("--crop-prob", type=float, default=0.5)
    # inference / post-processing
    parser.add_argument("--tta", action="store_true", help="Horizontal flip TTA (val tuning + test)")
    parser.add_argument("--tune-postprocess", action="store_true",
                        help="Search the vein threshold + min component area on VAL, apply to test")
    parser.add_argument("--vein-threshold", type=float, default=None)
    parser.add_argument("--min-vein-area", type=int, default=0)
    # other
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--previews", type=int, default=12)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    multiple = 32 if args.arch.startswith("smp") else 16
    if args.size < multiple or args.size % multiple:
        parser.error(f"size must be a multiple of {multiple} (e.g. 256/384/512).")
    if min(args.batch_size, args.epochs, args.patience, args.base_channels) < 1 or args.lr <= 0:
        parser.error("batch-size, epochs, patience, base-channels and lr must be positive.")
    if not (0 < args.val_fraction < 1 and 0 < args.test_fraction < 1 and
            args.val_fraction + args.test_fraction < 1):
        parser.error("val/test fractions must be positive and sum to less than 1.")
    if args.workers < 0 or args.previews < 0 or (args.test_only and args.check_only):
        parser.error("workers/previews cannot be negative; test-only and check-only cannot be combined.")
    if not (0.0 <= args.hflip_prob <= 1.0 and 0.0 <= args.vflip_prob <= 1.0):
        parser.error("flip probabilities must be between 0 and 1.")
    if args.rotation_deg < 0 or not (0.0 <= args.contrast_jitter < 1.0):
        parser.error("rotation-deg cannot be negative; contrast-jitter must be between 0 and 1.")
    if not (0.05 <= args.scale_min <= 1.0) or not (0.0 <= args.ema < 1.0):
        parser.error("scale-min must be in 0.05..1 and ema in 0..1.")

    seed_everything(args.seed)
    root, output = Path(args.data_root).resolve(), Path(args.output).resolve()
    if not root.is_dir():
        parser.error(f"Data folder not found: {root}. Fix --data-root or DATA_ROOT.")
    output.mkdir(parents=True, exist_ok=True)
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device_name = args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available here; use --device cpu.")
    device = torch.device(device_name)

    if abs(args.ce_weight + args.tversky_weight + args.iou_weight - 1.0) > 1e-6:
        raise ValueError("ce-weight + tversky-weight + iou-weight must sum to 1.0.")
    if args.tversky_alpha < 0 or args.tversky_beta < 0 or args.tversky_gamma <= 0:
        raise ValueError("Tversky alpha/beta cannot be negative; gamma must be positive.")
    if min(args.ce_bg, args.ce_arm, args.ce_vein,
           args.arm_loss_weight, args.vein_loss_weight) <= 0:
        raise ValueError("Loss class weights must be positive.")

    checkpoint_path = output / "best_model.pt"
    checkpoint = None
    if args.test_only:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        for key in ("size", "base_channels", "arch", "norm", "dropout", "encoder", "scse",
                    "keep_aspect"):
            if key in config:
                setattr(args, key, config[key])
        rows = checkpoint["split_rows"]
    else:
        if checkpoint_path.exists() or (output / "splits.csv").exists():
            parser.error("This output folder already holds an experiment. Choose a new --output or use --test-only.")
        pairs, report = collect_pairs(root, args.image_folder, args.mask_folder,
                                      args.groups_csv, args.allow_unpaired,
                                      args.deduplicate, args.exclude_conflicts)
        write_csv(output / "unmatched_files.csv", report["unmatched_files"],
                  ["image", "mask", "reason"])
        write_csv(output / "duplicate_files.csv", report["duplicate_files"],
                  ["kept_image", "skipped_image", "skipped_mask", "reason"])
        write_csv(output / "conflicting_masks.csv", report["conflict_files"],
                  ["image", "mask", "reason"])
        if args.reuse_splits:
            rows = load_reused_splits(args.reuse_splits, pairs)
        else:
            rows = split_pairs(pairs, args.val_fraction, args.test_fraction, args.seed)
        report["split_images"] = {s: sum(r["split"] == s for r in rows)
                                  for s in ("train", "val", "test")}
        for s in ("train", "val", "test"):
            subset = [r for r in rows if r["split"] == s]
            if not any(np.any(np.asarray(Image.fromarray(read_mask(root / r["mask"])).resize(
                    (args.size, args.size), Image.Resampling.NEAREST)) == 2) for r in subset):
                raise ValueError(f"{s} split has no vein pixels after resizing.")
        write_json(output / "data_check.json", report)
        write_csv(output / "splits.csv", rows, ["image", "mask", "group", "split"])
        write_json(output / "config.json", {**vars(args), "torch_version": str(torch.__version__),
                                           "class_names": CLASS_NAMES,
                                           "device_used": device_name})
        print(json.dumps({k: v for k, v in report.items()
                          if k not in {"unmatched_files", "duplicate_files", "conflict_files"}},
                         indent=2, ensure_ascii=False))
        if not args.groups_csv:
            print("WARNING: No person IDs given; the split is per image. Images of the same person "
                  "may end up in both train and test -> optimistic scores. Use --groups-csv.")
        if args.check_only:
            print("Check complete. Choose a NEW --output folder for training.")
            return

    aug = {k: getattr(args, k) for k in (
        "hflip_prob", "vflip_prob", "rotation_deg", "contrast_jitter", "brightness_jitter",
        "gamma_jitter", "blur_prob", "noise_std", "scale_min", "crop_prob")}
    subsets = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    loaders = {}
    for s in subsets:
        dataset = VeinDataset(root, subsets[s], args.size, augment=s == "train", aug=aug,
                              keep_aspect=args.keep_aspect)
        loaders[s] = DataLoader(dataset, batch_size=args.batch_size, shuffle=s == "train",
                                num_workers=args.workers, pin_memory=device_name == "cuda",
                                worker_init_fn=seed_worker, drop_last=False,
                                generator=torch.Generator().manual_seed(args.seed))

    model = build_model(args, pretrained=checkpoint is None).to(device)
    ce_weights = torch.tensor([args.ce_bg, args.ce_arm, args.ce_vein],
                              dtype=torch.float32, device=device)
    loss_kwargs = {"ce_weights": ce_weights, "ce_weight": args.ce_weight,
                   "tversky_weight": args.tversky_weight, "iou_weight": args.iou_weight,
                   "tversky_alpha": args.tversky_alpha, "tversky_beta": args.tversky_beta,
                   "tversky_gamma": args.tversky_gamma, "arm_weight": args.arm_loss_weight,
                   "vein_weight": args.vein_loss_weight, "cldice_weight": args.cldice_weight,
                   "cldice_iters": args.cldice_iters}
    print(f"Device: {device} | Model: {args.arch}"
          f"{' / ' + args.encoder if args.arch.startswith('smp') else ''} | "
          f"Parametre: {sum(p.numel() for p in model.parameters()):,} | Input: 1x{args.size}^2")

    if checkpoint is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay)
        scheduler = make_scheduler(optimizer, args)
        scaler = torch.amp.GradScaler("cuda", enabled=device_name == "cuda")
        ema = ModelEMA(model, args.ema) if args.ema > 0 else None
        best, stale, history = -1.0, 0, []
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            train_loss, train_scores = run_epoch(model, loaders["train"], device, loss_kwargs,
                                                 optimizer=optimizer, scaler=scaler,
                                                 grad_clip=args.grad_clip, ema=ema)
            eval_model = ema.ema if ema is not None else model
            val_loss, val_scores = run_epoch(eval_model, loaders["val"], device, loss_kwargs)
            score = val_scores["vein"]["iou"]
            if score is None:
                raise ValueError("Validation vein IoU is undefined; check the masks.")
            lr_now = optimizer.param_groups[0]["lr"]
            if args.scheduler == "plateau":
                scheduler.step(score)
            else:
                scheduler.step()
            record = {"epoch": epoch, "seconds": round(time.time() - start, 2),
                      "train_loss": train_loss, "val_loss": val_loss, "lr": lr_now}
            for m in ("dice", "precision", "recall", "iou"):
                record[f"train_vein_{m}"] = train_scores["vein"][m]
                record[f"val_vein_{m}"] = val_scores["vein"][m]
            history.append(record)
            write_csv(output / "training_history.csv", history, list(record))
            print(f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f}/{val_loss:.4f} | "
                  f"lr={lr_now:.2e} | val vein Dice={fmt(val_scores['vein']['dice'])} "
                  f"P={fmt(val_scores['vein']['precision'])} "
                  f"R={fmt(val_scores['vein']['recall'])} IoU={fmt(score)}")
            if score > best:
                best, stale = score, 0
                torch.save({"model_state": eval_model.state_dict(), "epoch": epoch,
                            "architecture": args.arch, "best_val_vein_iou": best,
                            "best_val_vein_dice": val_scores["vein"]["dice"],
                            "best_val_vein_precision": val_scores["vein"]["precision"],
                            "best_val_vein_recall": val_scores["vein"]["recall"],
                            "config": vars(args), "split_rows": rows,
                            "class_names": CLASS_NAMES}, checkpoint_path)
            else:
                stale += 1
            if stale >= args.patience:
                print(f"Early stopping: {args.patience} epochs without val IoU improvement.")
                break
        plot_history(history, output)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model.load_state_dict(checkpoint["model_state"])
    print(f"Best epoch={checkpoint['epoch']}; val vein IoU="
          f"{fmt(checkpoint.get('best_val_vein_iou'))} "
          f"Dice={fmt(checkpoint.get('best_val_vein_dice'))}")

    vein_thr, min_area = args.vein_threshold, args.min_vein_area
    if args.tune_postprocess:
        if "postprocess" in checkpoint:
            pp = checkpoint["postprocess"]
        else:
            thresholds = [None] + [round(t, 2) for t in np.arange(0.25, 0.751, 0.05)]
            pp = tune_postprocess(model, loaders["val"], device, args.tta, thresholds,
                                  [0, 16, 32, 64, 128], output)
            checkpoint["postprocess"] = pp
            torch.save(checkpoint, checkpoint_path)
        vein_thr, min_area = pp["vein_threshold"], pp["min_vein_area"]
    evaluate_test(model, loaders["test"], device, output, args.previews, loss_kwargs,
                  tta=args.tta, vein_thr=vein_thr, min_area=min_area)


if __name__ == "__main__":
    main()  # This guard is required for DataLoader on Windows.
