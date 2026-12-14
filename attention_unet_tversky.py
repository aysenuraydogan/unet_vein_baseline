r"""Attention U-Net + Focal Tversky + Soft IoU for NIR vein segmentation.

Usage example:
    python attention_unet_tversky.py --data-root ".\damar_data\final_dataset" \
        --allow-unpaired --deduplicate --exclude-conflicts \
        --output ".\damar_data\runs\attention_unet_tversky"

Classes: 0=background, 1=arm, 2=vein.
Model: Attention U-Net.
Loss: weighted CrossEntropy + Focal Tversky + Soft IoU.
"""

from __future__ import annotations



import argparse

import csv

import hashlib

import json

import random

import re

import time

from pathlib import Path



import numpy as np

from PIL import Image, ImageOps, ImageEnhance

import torch

from torch import nn

import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm



# VS Code'da Run Python File kullanacaksan SADECE bu yolu degistirebilirsin.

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

    # Eslesen adlar: abc.png/abc.png veya abc_image.png/abc_mask.png.

    # Ayni anahtara iki dosya gelirse sessizce secmek yerine hata verilir.

    return re.sub(r"(?:[_-](?:image|img|mask|label|seg|preprocessed|nir))+$",

                  "", Path(path).stem.lower())





def index_files(folder):

    if not folder.is_dir():

        raise ValueError(f"Klasor bulunamadi: {folder}")

    result = {}

    for path in sorted(folder.rglob("*")):

        if path.is_file() and path.suffix.lower() in EXTENSIONS:

            key = matching_key(path)

            if key in result:

                raise ValueError(f"Ayni eslesme anahtari: {result[key]} ve {path}. "

                                 "Dosya adlari benzersiz olmali.")

            result[key] = path

    if not result:

        raise ValueError(f"Goruntu dosyasi bulunamadi: {folder}")

    return result





def read_mask(path):

    # Palette ('P') PNG'lerde RGB'ye cevirmek SINIF ID'lerini bozar.

    with Image.open(path) as im:

        mask = np.asarray(im)

    if mask.ndim != 2:

        raise ValueError(f"Maske tek kanalli/sinif ID'li olmali: {path}; "

                         f"shape={mask.shape}. RGB renkleri otomatik tahmin edilmez.")

    values = np.unique(mask)

    if not np.isin(values, [0, 1, 2]).all():

        raise ValueError(f"Maske {path}: degerler={values.tolist()[:20]}. "

                         "Bu kod 0=arka plan, 1=kol, 2=damar bekliyor. "

                         "0/255 maskeyi /255 ile cevirme; once etiket duzenini dogrula.")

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

        raise ValueError(f"Tum dosyalar eslesmedi. Maskesiz={len(missing)} "

                         f"ornek={missing[:5]}; goruntusuz={len(extra)} ornek={extra[:5]}. "

                         "Adlari kontrol et. Sadece eslesen ciftlerle devam etmek icin "

                         "--allow-unpaired kullan; atlanan dosyalar raporlanir.")

    if missing or extra:

        print(f"UYARI: {len(missing)} maskesiz ve {len(extra)} goruntusuz dosya "

              "egitim disinda tutuluyor. Orijinal dosyalar silinmez.")

    images = {k: p for k, p in images.items() if k in masks}

    if len(images) < 3:

        raise ValueError("En az 3 eslesen goruntu-maske cifti gerekiyor.")

    groups = {}

    if groups_csv:

        with Path(groups_csv).open(encoding="utf-8-sig", newline="") as f:

            reader = csv.DictReader(f)

            if not {"image", "group"}.issubset(reader.fieldnames or []):

                raise ValueError("groups CSV basliklari image,group olmali.")

            for row in reader:

                key = matching_key(row["image"])

                group = row["group"].strip()

                if not group or key in groups:

                    raise ValueError(f"Bos/tekrarlanan grup satiri: {row}")

                groups[key] = group

        if set(images) - set(groups):

            raise ValueError("groups CSV her goruntunun kisi/oturum kimligini icermeli.")

    pairs, counts, no_vein, hashes = [], np.zeros(3, dtype=np.int64), 0, {}

    duplicates = []

    seen_members, conflict_digests = {}, set()

    for key, image_path in tqdm(images.items(), desc="Veri kontrolu"):

        mask_path = masks[key]

        mask = read_mask(mask_path)

        with Image.open(image_path) as im:

            if im.mode in {"I", "F"} or im.mode.startswith("I;16"):

                raise ValueError(f"8-bit olmayan NIR goruntu: {image_path}. "

                                 "Once kontrollu bicimde 0..255 araligina normalize et.")

            gray = np.asarray(im.convert("L"))

            if im.size != (mask.shape[1], mask.shape[0]):

                raise ValueError(f"Boyut uyusmazligi: {image_path}, {mask_path}")

        # Ayni piksel goruntusunun farkli isimli kopyalari bolmeler arasi sizmasin.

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

                raise ValueError(f"Ayni goruntunun MASKELERI FARKLI: {kept_image} ve "

                                 f"{image_path}. Etiketleri incele veya bu goruntunun tum "

                                 "kopyalarini disarida tutmak icin --exclude-conflicts ekle.")

            if groups_csv and groups[key] != kept_group:

                raise ValueError(f"Ayni goruntunun kisi kimlikleri farkli: {kept_image} ve "

                                 f"{image_path}. groups CSV eslestirmesini kontrol et.")

            if not deduplicate:

                raise ValueError(f"Ayni goruntu ve maske cifti: {kept_image} ve {image_path}. "

                                 "Kopyalari silmeden tek ornek kullanmak icin --deduplicate ekle.")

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

        print(f"UYARI: {len(conflicts)} celiskili etiketli dosya ({len(conflict_digests)} "

              "ayni goruntu grubu) tamamen disarida tutuldu; dosyalar silinmedi.")

    if len(pairs) < 3:

        raise ValueError("Filtrelemeden sonra en az 3 bagimsiz goruntu-maske cifti gerekiyor.")

    if not counts[2]:

        raise ValueError("Hicbir maskede 2=damar yok; sinif kodlarini kontrol et.")

    report = {"pairs": len(pairs), "images_without_vein": no_vein,

              "class_pixel_counts": dict(zip(CLASS_NAMES, counts.tolist())),

              "class_percent": dict(zip(CLASS_NAMES, (100 * counts / counts.sum()).tolist())),

              "split_unit": "group" if groups_csv else "image",

              "unmatched_images": len(missing), "unmatched_masks": len(extra),

              "unmatched_files": unmatched, "duplicate_pairs_skipped": len(duplicates),

              "duplicate_files": duplicates, "conflicting_files_excluded": len(conflicts),

              "conflict_files": conflicts}

    if duplicates:

        print(f"UYARI: {len(duplicates)} ayni goruntu-maske kopyasi bolmeden once "

              "disarida tutuldu. Dosyalar silinmedi.")

    return pairs, report





def split_pairs(pairs, val_fraction, test_fraction, seed):

    groups = sorted({p["group"] for p in pairs})

    if len(groups) < 3:

        raise ValueError("Train/val/test icin en az 3 ayri goruntu/grup gerekiyor.")

    random.Random(seed).shuffle(groups)

    n_val = max(1, round(len(groups) * val_fraction))

    n_test = max(1, round(len(groups) * test_fraction))

    if n_val + n_test >= len(groups):

        raise ValueError("Bu oranlarla egitim grubu kalmiyor; veri/oranlari kontrol et.")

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
        raise ValueError(f"Reuse split dosyasi bulunamadi: {csv_path}")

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
                f"Reuse splits CSV sutunlari {sorted(required)} olmali: {csv_path}"
            )

        for row in reader:
            split = row["split"].strip().lower()
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Gecersiz split degeri: {row}")

            key = (row["image"], row["mask"])
            if key not in valid_pairs:
                raise ValueError(
                    "Reuse split icindeki goruntu/mask mevcut filtrelenmis veriyle eslesmiyor: "
                    f"{row['image']} | {row['mask']}"
                )

            rows.append({
                "image": row["image"],
                "mask": row["mask"],
                "group": row["group"],
                "split": split,
            })

    if not rows:
        raise ValueError("Reuse splits CSV bos.")

    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    if min(counts.values()) < 1:
        raise ValueError(f"Reuse split train/val/test'in hepsini icermeli: {counts}")

    print(f"Split tekrar kullaniliyor: {csv_path}")
    print(f"  train={counts['train']} val={counts['val']} test={counts['test']}")
    return rows




class VeinDataset(Dataset):
    def __init__(
        self,
        root,
        rows,
        size,
        augment=False,
        hflip_prob=0.5,
        rotation_deg=10.0,
        contrast_jitter=0.10,
    ):
        self.root = root
        self.rows = rows
        self.size = size
        self.augment = augment
        self.hflip_prob = hflip_prob
        self.rotation_deg = rotation_deg
        self.contrast_jitter = contrast_jitter

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        with Image.open(self.root / row["image"]) as im:
            image = im.convert("L").resize(
                (self.size, self.size), Image.Resampling.BILINEAR
            )

        mask = Image.fromarray(read_mask(self.root / row["mask"])).resize(
            (self.size, self.size), Image.Resampling.NEAREST
        )

        if self.augment:
            # Horizontal flip: geometry must be identical for image and mask.
            if random.random() < self.hflip_prob:
                image = ImageOps.mirror(image)
                mask = ImageOps.mirror(mask)

            # Small rotation: useful for orientation variation without heavily
            # distorting thin vessels. Mask always uses nearest-neighbour.
            if self.rotation_deg > 0:
                angle = random.uniform(-self.rotation_deg, self.rotation_deg)
                image = image.rotate(
                    angle,
                    resample=Image.Resampling.BILINEAR,
                    fillcolor=0,
                )
                mask = mask.rotate(
                    angle,
                    resample=Image.Resampling.NEAREST,
                    fillcolor=0,
                )

            # Contrast augmentation only changes the input image, not the mask.
            if self.contrast_jitter > 0:
                factor = random.uniform(
                    1.0 - self.contrast_jitter,
                    1.0 + self.contrast_jitter,
                )
                image = ImageEnhance.Contrast(image).enhance(factor)

        x = torch.from_numpy(
            np.asarray(image, dtype=np.float32).copy() / 255.0
        ).unsqueeze(0)
        y = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())

        return x, y, idx




class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.layers = nn.Sequential(

            nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.ReLU(inplace=True))



    def forward(self, x):

        return self.layers(x)





class UNet(nn.Module):

    """4 pooling + 4 skip; 64/128/256/512/1024 varsayilan kanal sayilari."""

    def __init__(self, base=64):

        super().__init__()

        widths = [base * 2**i for i in range(5)]

        self.encoder = nn.ModuleList([DoubleConv(1, widths[0])] +

                                    [DoubleConv(widths[i - 1], widths[i]) for i in range(1, 5)])

        self.pool = nn.MaxPool2d(2)

        self.up = nn.ModuleList([nn.ConvTranspose2d(widths[i], widths[i - 1], 2, stride=2)

                                for i in range(4, 0, -1)])

        self.decoder = nn.ModuleList([DoubleConv(widths[i], widths[i - 1])

                                     for i in range(4, 0, -1)])

        self.head = nn.Conv2d(base, 3, 1)



    def forward(self, x):

        skips = []

        for block in self.encoder[:-1]:

            x = block(x)

            skips.append(x)

            x = self.pool(x)

        x = self.encoder[-1](x)

        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):

            x = up(x)

            x = block(torch.cat([skip, x], dim=1))

        return self.head(x)  # [B,3,H,W] logits; siniflar softmax/argmax ile secilir.





class AttentionGate(nn.Module):

    def __init__(self, gate_channels, skip_channels, inter_channels):

        super().__init__()

        self.gate_conv = nn.Conv2d(gate_channels, inter_channels, kernel_size=1)

        self.skip_conv = nn.Conv2d(skip_channels, inter_channels, kernel_size=1)

        self.psi = nn.Sequential(

            nn.Conv2d(inter_channels, 1, kernel_size=1),

            nn.Sigmoid())

        self.relu = nn.ReLU(inplace=True)



    def forward(self, g, x):

        attention = self.relu(self.gate_conv(g) + self.skip_conv(x))

        return x * self.psi(attention)





class AttentionUNet(nn.Module):

    """UNet encoder/decoder with attention-gated encoder skip connections."""

    def __init__(self, base=64):

        super().__init__()

        widths = [base * 2**i for i in range(5)]

        self.encoder = nn.ModuleList([DoubleConv(1, widths[0])] +

                                    [DoubleConv(widths[i - 1], widths[i]) for i in range(1, 5)])

        self.pool = nn.MaxPool2d(2)

        self.up = nn.ModuleList([nn.ConvTranspose2d(widths[i], widths[i - 1], 2, stride=2)

                                for i in range(4, 0, -1)])

        self.attention = nn.ModuleList([

            AttentionGate(widths[i - 1], widths[i - 1], widths[i - 1] // 2)

            for i in range(4, 0, -1)])

        self.decoder = nn.ModuleList([DoubleConv(widths[i], widths[i - 1])

                                     for i in range(4, 0, -1)])

        self.head = nn.Conv2d(base, 3, 1)



    def forward(self, x):

        skips = []

        for block in self.encoder[:-1]:

            x = block(x)

            skips.append(x)

            x = self.pool(x)

        x = self.encoder[-1](x)

        for up, attention, block, skip in zip(

                self.up, self.attention, self.decoder, reversed(skips)):

            x = up(x)

            skip = attention(g=x, x=skip)

            x = block(torch.cat([skip, x], dim=1))

        return self.head(x)





def segmentation_loss(
    logits,
    target,
    ce_weights=None,
    ce_weight=0.30,
    tversky_weight=0.50,
    iou_weight=0.20,
    tversky_alpha=0.40,
    tversky_beta=0.60,
    tversky_gamma=1.33,
    arm_weight=0.30,
    vein_weight=0.70,
):
    """Weighted CE + Focal Tversky + Soft IoU.

    Tversky:
        TP / (TP + alpha*FP + beta*FN)

    beta > alpha gives a little more penalty to missed vein pixels (FN),
    which can improve recall for thin vessels.
    """
    probs = logits.float().softmax(dim=1)
    labels = F.one_hot(target, num_classes=3).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    eps = 1e-6

    # 1) Weighted cross entropy
    ce = F.cross_entropy(logits, target, weight=ce_weights)

    # Foreground only: arm=1, vein=2
    p = probs[:, 1:]
    y = labels[:, 1:]

    tp = (p * y).sum(dims)
    fp = (p * (1.0 - y)).sum(dims)
    fn = ((1.0 - p) * y).sum(dims)

    # 2) Focal Tversky loss
    tversky = (tp + eps) / (
        tp + tversky_alpha * fp + tversky_beta * fn + eps
    )
    focal_tversky_per_class = (1.0 - tversky).pow(tversky_gamma)

    # Give vein more importance than arm.
    fg_weights = torch.tensor(
        [arm_weight, vein_weight],
        device=logits.device,
        dtype=probs.dtype,
    )
    fg_weights = fg_weights / fg_weights.sum()
    focal_tversky = (focal_tversky_per_class * fg_weights).sum()

    # 3) Soft IoU loss
    soft_iou = (tp + eps) / (tp + fp + fn + eps)
    soft_iou_loss = ((1.0 - soft_iou) * fg_weights).sum()

    total = (
        ce_weight * ce
        + tversky_weight * focal_tversky
        + iou_weight * soft_iou_loss
    )
    return total





def confusion_matrix(pred, target):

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





def run_epoch(model, loader, device, loss_kwargs, optimizer=None, scaler=None, grad_clip=0.0):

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

                raise ValueError("Loss NaN/Inf oldu; veriyi ve ogrenme hizini kontrol et.")

            if training:

                scaler.scale(loss).backward()

                if grad_clip and grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

                scaler.step(optimizer)

                scaler.update()

            cm += confusion_matrix(logits.detach().argmax(1), y)

            loss_sum += loss.item() * len(x)

            count += len(x)

    return loss_sum / count, scores_from_confusion(cm.numpy())





def fmt(value):

    return "N/A" if value is None else f"{value:.4f}"





def plot_history(history, output):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    for ax, metric in zip(axes.flat, ["loss", "vein_dice", "vein_precision",

                                      "vein_recall", "vein_iou"]):

        for split in ["train", "val"]:

            ax.plot([r["epoch"] for r in history], [r[f"{split}_{metric}"] for r in history], label=split)

        ax.set(xlabel="Epoch", title=metric)

        ax.legend()

        ax.grid(alpha=0.25)

    axes.flat[-1].set_visible(False)

    fig.tight_layout()

    fig.savefig(output / "training_curves.png", dpi=150)

    plt.close(fig)





def evaluate_test(model, loader, device, output, previews, loss_kwargs):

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

            logits = model(x.to(device))

            total_loss += segmentation_loss(logits, y.to(device), **loss_kwargs).item() * len(x)

            pred = logits.argmax(1).cpu()

            for j, idx in enumerate(indices.tolist()):

                sample_cm = confusion_matrix(pred[j], y[j])

                cm += sample_cm

                metrics = scores_from_confusion(sample_cm.numpy())

                row = loader.dataset.rows[idx]

                per_image.append({"image": row["image"], **{

                    f"{c}_{m}": metrics[c][m] for c in CLASS_NAMES

                    for m in ("dice", "precision", "recall", "iou")}})

                name = f"{idx:05d}_{Path(row['image']).stem}"

                Image.fromarray(pred[j].numpy().astype(np.uint8)).save(pred_folder / f"{name}_mask.png")

                if count < previews:

                    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

                    gray = x[j, 0].numpy()

                    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=1)

                    axes[1].imshow(y[j], cmap=colors, vmin=0, vmax=2)

                    axes[2].imshow(pred[j], cmap=colors, vmin=0, vmax=2)

                    axes[3].imshow(gray, cmap="gray", vmin=0, vmax=1)

                    axes[3].imshow(np.ma.masked_where(pred[j].numpy() != 2, pred[j].numpy()),

                                   cmap=colors, vmin=0, vmax=2, alpha=0.6)

                    for ax, title in zip(axes, ["Input", "Ground truth", "Prediction", "Vein overlay"]):

                        ax.set_title(title)

                        ax.axis("off")

                    fig.suptitle(

                        f"Vein Dice={fmt(metrics['vein']['dice'])} | "

                        f"Precision={fmt(metrics['vein']['precision'])} | "

                        f"Recall={fmt(metrics['vein']['recall'])} | "

                        f"IoU={fmt(metrics['vein']['iou'])}")

                    fig.tight_layout()

                    fig.savefig(pred_folder / f"{name}_preview.png", dpi=130)

                    plt.close(fig)

                count += 1

    metrics = scores_from_confusion(cm.numpy())

    metrics.update({"test_images": count, "loss": total_loss / count,

                    "confusion_matrix_rows_true_columns_pred": cm.tolist(),

                    "aggregation": "global pixel counts across all test images",

                    "resolution": loader.dataset.size,

                    "undefined_metric_policy": "null when that metric's denominator is zero"})

    write_json(output / "test_metrics.json", metrics)

    write_csv(output / "test_per_image.csv", per_image, list(per_image[0]))

    print("\nTEST SONUCU (ayri tutulmus test verisi)")

    for c in CLASS_NAMES:

        print(f"  {c:12s} Dice={fmt(metrics[c]['dice'])}  "

              f"Precision={fmt(metrics[c]['precision'])}  "

              f"Recall={fmt(metrics[c]['recall'])}  IoU={fmt(metrics[c]['iou'])}")

    print(f"  Foreground mean Dice={fmt(metrics['foreground_mean_dice'])}")

    print(f"  Foreground mean Precision={fmt(metrics['foreground_mean_precision'])}  "

          f"Recall={fmt(metrics['foreground_mean_recall'])}")

    print(f"Sonuclar: {output}")





def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--data-root", default=DATA_ROOT)

    parser.add_argument("--image-folder", default="preprocessed_images")

    parser.add_argument("--mask-folder", default="masks")

    parser.add_argument("--output", default="runs/attention_unet_tversky")

    parser.add_argument("--groups-csv", help="image,group sutunlu kisi/oturum dosyasi")

    parser.add_argument("--allow-unpaired", action="store_true",

                        help="Eslesmeyenleri raporla, yalnizca eslesen ciftleri kullan")

    parser.add_argument("--deduplicate", action="store_true",

                        help="Ayni goruntu VE maskenin kopyalarini raporla, birini kullan")

    parser.add_argument("--exclude-conflicts", action="store_true",

                        help="Ayni goruntunun maskeleri farkliysa tum grubunu raporla ve disarida tut")

    parser.add_argument("--reuse-splits",
                        help="Onceki bir splits.csv dosyasindaki train/val/test bolmesini aynen kullan")

    parser.add_argument("--val-fraction", type=float, default=0.15)

    parser.add_argument("--test-fraction", type=float, default=0.15)

    parser.add_argument("--size", type=int, default=512)

    parser.add_argument("--base-channels", type=int, default=64)

    parser.add_argument("--batch-size", type=int, default=2)

    parser.add_argument("--epochs", type=int, default=50)

    parser.add_argument("--patience", type=int, default=10)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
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
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--hflip-prob", type=float, default=0.50)
    parser.add_argument("--rotation-deg", type=float, default=10.0)
    parser.add_argument("--contrast-jitter", type=float, default=0.10)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--workers", type=int, default=0)

    parser.add_argument("--previews", type=int, default=12)

    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    parser.add_argument("--check-only", action="store_true", help="Egitmeden veri kontrolu/bolme")

    parser.add_argument("--test-only", action="store_true", help="Kayitli best_model.pt ile testi tekrarla")

    args = parser.parse_args()

    if args.size < 16 or args.size % 16:

        parser.error("size en az 16 ve 16'nin kati olmali (256/512 gibi).")

    if min(args.batch_size, args.epochs, args.patience, args.base_channels) < 1 or args.lr <= 0:

        parser.error("batch-size, epochs, patience, base-channels ve lr pozitif olmali.")

    if not (0 < args.val_fraction < 1 and 0 < args.test_fraction < 1 and

            args.val_fraction + args.test_fraction < 1):

        parser.error("val/test oranlari pozitif olmali ve toplamlari 1'den kucuk olmali.")

    if args.workers < 0 or args.previews < 0 or (args.test_only and args.check_only):

        parser.error("workers/previews negatif olamaz; test-only ve check-only birlikte kullanilamaz.")

    if not (0.0 <= args.hflip_prob <= 1.0):
        parser.error("hflip-prob 0 ile 1 arasinda olmali.")
    if args.rotation_deg < 0 or not (0.0 <= args.contrast_jitter < 1.0):
        parser.error("rotation-deg negatif olamaz; contrast-jitter 0 ile 1 arasinda olmali.")

    seed_everything(args.seed)

    root, output = Path(args.data_root).resolve(), Path(args.output).resolve()

    if not root.is_dir():

        parser.error(f"Veri klasoru bulunamadi: {root}. --data-root veya DATA_ROOT'u duzelt.")

    output.mkdir(parents=True, exist_ok=True)

    device_name = "cuda" if torch.cuda.is_available() else "cpu"

    if args.device != "auto":

        device_name = args.device

    if device_name == "cuda" and not torch.cuda.is_available():

        parser.error("Bu ortamda CUDA kullanilamiyor; --device cpu kullan.")

    device = torch.device(device_name)

    loss_sum_weights = args.ce_weight + args.tversky_weight + args.iou_weight
    if abs(loss_sum_weights - 1.0) > 1e-6:
        raise ValueError("ce-weight + tversky-weight + iou-weight toplamı 1.0 olmalı.")
    if args.tversky_alpha < 0 or args.tversky_beta < 0 or args.tversky_gamma <= 0:
        raise ValueError("Tversky alpha/beta negatif olamaz; gamma pozitif olmalı.")
    if min(args.ce_bg, args.ce_arm, args.ce_vein,
           args.arm_loss_weight, args.vein_loss_weight) <= 0:
        raise ValueError("Loss class weight değerleri pozitif olmalı.")

    ce_weights = torch.tensor(
        [args.ce_bg, args.ce_arm, args.ce_vein],
        dtype=torch.float32,
        device=device,
    )

    checkpoint_path = output / "best_model.pt"

    checkpoint = None

    if args.test_only:

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

        config = checkpoint["config"]

        args.size, args.base_channels = config["size"], config["base_channels"]

        # Checkpoint bolmesi yetkili kaynak: test-only yeni bir split uretmez.

        rows = checkpoint["split_rows"]

    else:

        if checkpoint_path.exists() or (output / "splits.csv").exists():

            parser.error("Bu output icinde onceki deney var. Yeni --output sec veya --test-only kullan.")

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

        report["split_images"] = {
            s: sum(r["split"] == s for r in rows)
            for s in ("train", "val", "test")
        }

        for s in ("train", "val", "test"):

            subset = [r for r in rows if r["split"] == s]

            resized_has_vein = any(np.any(np.asarray(Image.fromarray(

                read_mask(root / r["mask"])).resize((args.size, args.size),

                Image.Resampling.NEAREST)) == 2) for r in subset)

            if not resized_has_vein:

                raise ValueError(f"{s} bolmesinde yeniden boyutlandirma sonrasi damar yok. "

                                 "Grup dagilimini ve --size degerini kontrol et.")

        write_json(output / "data_check.json", report)

        write_csv(output / "splits.csv", rows, ["image", "mask", "group", "split"])

        write_json(output / "config.json", {**vars(args), "model": "AttentionUNet",

                                           "torch_version": str(torch.__version__),

                                           "class_names": CLASS_NAMES, "device_used": device_name})

        print(json.dumps({k: v for k, v in report.items()

                          if k not in {"unmatched_files", "duplicate_files", "conflict_files"}},

                         indent=2, ensure_ascii=False))

        if not args.groups_csv:

            print("UYARI: Kisi kimligi verilmedi; bolme goruntu bazli. Ayni kisinin farkli "

                  "goruntuleri ayrilabilir. Yeni kisilerde genelleme icin --groups-csv kullan.")

        if args.check_only:

            print("Kontrol tamamlandi. Egitim icin YENI bir --output klasoru sec.")

            return

    subsets = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}

    loaders = {}

    for s in subsets:

        dataset = VeinDataset(
            root,
            subsets[s],
            args.size,
            augment=s == "train",
            hflip_prob=args.hflip_prob,
            rotation_deg=args.rotation_deg,
            contrast_jitter=args.contrast_jitter,
        )

        loaders[s] = DataLoader(dataset, batch_size=args.batch_size, shuffle=s == "train",

                                num_workers=args.workers, pin_memory=device_name == "cuda",

                                generator=torch.Generator().manual_seed(args.seed))

    model = AttentionUNet(args.base_channels).to(device)
    loss_kwargs = {
        "ce_weights": ce_weights,
        "ce_weight": args.ce_weight,
        "tversky_weight": args.tversky_weight,
        "iou_weight": args.iou_weight,
        "tversky_alpha": args.tversky_alpha,
        "tversky_beta": args.tversky_beta,
        "tversky_gamma": args.tversky_gamma,
        "arm_weight": args.arm_loss_weight,
        "vein_weight": args.vein_loss_weight,
    }

    print(f"Cihaz: {device} | Parametre: {sum(p.numel() for p in model.parameters()):,} | "

          f"Giris: 1x{args.size}x{args.size} | Cikis: 3x{args.size}x{args.size}")

    print(
        f"Loss: {args.ce_weight:.2f}*WeightedCE + "
        f"{args.tversky_weight:.2f}*FocalTversky + "
        f"{args.iou_weight:.2f}*SoftIoU | "
        f"Tversky alpha={args.tversky_alpha:.2f} "
        f"beta={args.tversky_beta:.2f} gamma={args.tversky_gamma:.2f}"
    )
    print(
        f"CE class weights: bg={args.ce_bg:.2f}, arm={args.ce_arm:.2f}, "
        f"vein={args.ce_vein:.2f} | "
        f"Foreground loss weights: arm={args.arm_loss_weight:.2f}, "
        f"vein={args.vein_loss_weight:.2f}"
    )

    if checkpoint is None:

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=args.lr_factor,
            patience=args.lr_patience, min_lr=args.min_lr)


        scaler = torch.amp.GradScaler("cuda", enabled=device_name == "cuda")

        best, stale, history = -1.0, 0, []

        for epoch in range(1, args.epochs + 1):

            start = time.time()

            train_loss, train_scores = run_epoch(
                model,
                loaders["train"],
                device,
                loss_kwargs,
                optimizer=optimizer,
                scaler=scaler,
                grad_clip=args.grad_clip,
            )

            val_loss, val_scores = run_epoch(
                model,
                loaders["val"],
                device,
                loss_kwargs,
            )

            score = val_scores["vein"]["iou"]
            scheduler.step(score)

            if score is None:

                raise ValueError("Validation damar IoU tanimsiz; maskeleri ve cozunurlugu kontrol et.")

            record = {"epoch": epoch, "seconds": round(time.time() - start, 2),

                      "train_loss": train_loss, "val_loss": val_loss, "lr": optimizer.param_groups[0]["lr"],

                      "train_vein_dice": train_scores["vein"]["dice"], "val_vein_dice": val_scores["vein"]["dice"],

                      "train_vein_precision": train_scores["vein"]["precision"],

                      "val_vein_precision": val_scores["vein"]["precision"],

                      "train_vein_recall": train_scores["vein"]["recall"],

                      "val_vein_recall": val_scores["vein"]["recall"],

                      "train_vein_iou": train_scores["vein"]["iou"],

                      "val_vein_iou": val_scores["vein"]["iou"]}

            history.append(record)

            write_csv(output / "training_history.csv", history, list(record))

            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"loss={train_loss:.4f}/{val_loss:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e} | "
                f"val damar Dice={fmt(val_scores['vein']['dice'])} "
                f"Precision={fmt(val_scores['vein']['precision'])} "
                f"Recall={fmt(val_scores['vein']['recall'])} "
                f"IoU={fmt(val_scores['vein']['iou'])}"
            )

            if score > best:

                best, stale = score, 0

                torch.save({"model_state": model.state_dict(), "epoch": epoch,

                            "architecture": "AttentionUNet",

                            "best_val_vein_iou": best,
                            "best_val_vein_dice": val_scores["vein"]["dice"],

                            "best_val_vein_precision": val_scores["vein"]["precision"],

                            "best_val_vein_recall": val_scores["vein"]["recall"],

                            "config": vars(args),

                            "split_rows": rows, "class_names": CLASS_NAMES}, checkpoint_path)

            else:

                stale += 1

            if stale >= args.patience:

                print(f"Early stopping: {args.patience} epoch boyunca validation IoU iyilesmedi.")

                break

        plot_history(history, output)

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model.load_state_dict(checkpoint["model_state"])

    print(
        f"En iyi epoch={checkpoint['epoch']}; "
        f"val damar IoU={fmt(checkpoint.get('best_val_vein_iou'))} "
        f"Dice={fmt(checkpoint.get('best_val_vein_dice'))} "
        f"Precision={fmt(checkpoint.get('best_val_vein_precision'))} "
        f"Recall={fmt(checkpoint.get('best_val_vein_recall'))}"
    )

    evaluate_test(model, loaders["test"], device, output, args.previews, loss_kwargs)





if __name__ == "__main__":

    main()  # Windows DataLoader icin bu koruma gereklidir.
