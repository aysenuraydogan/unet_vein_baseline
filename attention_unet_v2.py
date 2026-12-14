r"""Attention U-Net v2 for NIR vein segmentation (0=background, 1=arm, 2=vein).

v1'e gore eklenenler (hepsi komut satirindan acilip kapanir, ablation icin):
  * BatchNorm/GroupNorm'lu konvolusyon bloklari (--norm), darbogaz dropout
  * ImageNet on-egitimli encoder secenegi: --arch smp_unet --encoder resnet34
  * Rastgele olcekli kirpma + parlaklik/gamma/blur/gurultu artirmalari
  * Istege bagli clDice (ince damar baglantisi), EMA, cosine LR + warmup
  * TTA, damar olasilik esigi ve kucuk bilesen temizligi (VAL'de secilir)
  * Goruntu bazli ortalama Dice/IoU raporu

Ornek (adil kiyas icin ayni split'i kullan):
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



# =============================================================================
# v2: veri artirma, normalizasyonlu modeller, pretrained encoder, clDice,
#     EMA, cosine LR, TTA, damar esigi + kucuk bilesen temizligi (val'de ayarli)
# =============================================================================

def seed_worker(worker_id):
    # workers>0 iken her isci farkli ama tekrarlanabilir rastgelelik alsin.
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def to_square(img, fill=0):
    """En-boy oranini bozmadan kare tuvale yerlestir (ezilme yok)."""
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

        # 1) Rastgele olcekli kirpma: orijinal cozunurlukte yakinlastirir,
        #    ince damarlar 512'ye kuculurken kaybolmasin diye en etkili artirma.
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
            # Fotometrik artirmalar sadece goruntuye (NIR isik/kamera degiskenligi).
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
    """attention=False ise klasik U-Net. Sadece darbogaza dropout uygulanir."""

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
    """ImageNet on-egitimli encoder icin giris standardizasyonu (gri kanal)."""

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
        raise SystemExit("smp mimarileri icin: pip install segmentation-models-pytorch") from exc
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
    """Shit et al. 2021: ince/tubuler yapilarda baglantiyi (kopuk damar) cezalandirir."""
    sp, sy = soft_skel(p, iters), soft_skel(y, iters)
    tprec = ((sp * y).sum() + eps) / (sp.sum() + eps)
    tsens = ((sy * p).sum() + eps) / (sy.sum() + eps)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


def segmentation_loss(logits, target, ce_weights=None, ce_weight=0.30, tversky_weight=0.50,
                      iou_weight=0.20, tversky_alpha=0.40, tversky_beta=0.60,
                      tversky_gamma=1.33, arm_weight=0.30, vein_weight=0.70,
                      cldice_weight=0.0, cldice_iters=10):
    """Weighted CE + Focal Tversky + Soft IoU (+ istege bagli damar clDice)."""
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


# ------------------------------------------------------------------ metrikler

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
    """Agirliklarin ussel hareketli ortalamasi: kucuk veri setlerinde daha kararli val."""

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
                raise ValueError("Loss NaN/Inf oldu; veriyi ve ogrenme hizini kontrol et.")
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


# ------------------------------------------------------------------ cikarim

@torch.no_grad()
def predict_probs(model, x, tta=False):
    with torch.autocast(device_type=x.device.type, enabled=x.device.type == "cuda"):
        probs = model(x).float().softmax(1)
        if tta:  # yatay cevirme TTA: tahmini geri cevirip ortalama al
            probs = 0.5 * (probs + model(torch.flip(x, [3])).float().softmax(1).flip(3))
    return probs


def final_prediction(probs, vein_thr=None, min_area=0):
    """probs: [B,3,H,W] CPU tensor. vein_thr=None -> duz argmax."""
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
    """Damar olasilik esigi + min bilesen alani validation'da secilir (test'e dokunulmaz)."""
    if any(a > 0 for a in areas) and not scipy_available():
        print("UYARI: scipy yok; kucuk bilesen temizligi atlaniyor (pip install scipy).")
        areas = [0]
    model.eval()
    cache = []
    for x, y, _ in tqdm(loader, desc="Val olasiliklari"):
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
    print(f"Val'de secilen son-isleme: esik={best['vein_threshold'] or 'argmax'}, "
          f"min alan={best['min_vein_area']} px, val damar IoU={best['val_vein_iou']:.4f}")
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
                                   "(+ per_image_mean_* = goruntu bazli ortalama)",
                    "resolution": loader.dataset.size, "tta_hflip": tta,
                    "vein_threshold": vein_thr, "min_vein_area": min_area,
                    "undefined_metric_policy": "null when that metric's denominator is zero"})
    write_json(output / "test_metrics.json", metrics)
    write_csv(output / "test_per_image.csv", per_image, list(per_image[0]))
    print("\nTEST SONUCU (ayri tutulmus test verisi)")
    for c in CLASS_NAMES:
        print(f"  {c:12s} Dice={fmt(metrics[c]['dice'])}  "
              f"Precision={fmt(metrics[c]['precision'])}  "
              f"Recall={fmt(metrics[c]['recall'])}  IoU={fmt(metrics[c]['iou'])}")
    print(f"  Goruntu bazli ort. damar Dice={fmt(metrics['per_image_mean_vein_dice'])} "
          f"IoU={fmt(metrics['per_image_mean_vein_iou'])}")
    print(f"Sonuclar: {output}")


def make_scheduler(optimizer, args):
    if args.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=args.lr_factor,
            patience=args.lr_patience, min_lr=args.min_lr)
    warm, total, floor = args.warmup_epochs, args.epochs, args.min_lr / args.lr

    def lr_lambda(e):  # e = tamamlanan epoch sayisi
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
    parser.add_argument("--groups-csv", help="image,group sutunlu kisi/oturum dosyasi")
    parser.add_argument("--allow-unpaired", action="store_true")
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument("--exclude-conflicts", action="store_true")
    parser.add_argument("--reuse-splits",
                        help="Onceki splits.csv bolmesini aynen kullan (deneyleri adil kiyasla)")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--keep-aspect", action="store_true",
                        help="Goruntuyu ezmek yerine kareye pad'le")
    # model
    parser.add_argument("--arch", default="attention_unet",
                        choices=["attention_unet", "unet", "smp_unet", "smp_unetpp"])
    parser.add_argument("--norm", default="bn", choices=["bn", "gn", "none"],
                        help="Eski kodla birebir ayni model icin: none")
    parser.add_argument("--dropout", type=float, default=0.0, help="Darbogaz Dropout2d")
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--encoder", default="resnet34", help="smp encoder adi")
    parser.add_argument("--encoder-weights", default="imagenet", help="imagenet veya none")
    parser.add_argument("--scse", action="store_true", help="smp decoder'da scSE attention")
    # egitim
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
    parser.add_argument("--ema", type=float, default=0.0, help="EMA decay (or. 0.99); 0=kapali")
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
                        help="Damar clDice agirligi (toplama EK olarak; or. 0.2)")
    parser.add_argument("--cldice-iters", type=int, default=10)
    # artirma
    parser.add_argument("--hflip-prob", type=float, default=0.50)
    parser.add_argument("--vflip-prob", type=float, default=0.0)
    parser.add_argument("--rotation-deg", type=float, default=10.0)
    parser.add_argument("--contrast-jitter", type=float, default=0.10)
    parser.add_argument("--brightness-jitter", type=float, default=0.0)
    parser.add_argument("--gamma-jitter", type=float, default=0.0)
    parser.add_argument("--blur-prob", type=float, default=0.0)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--scale-min", type=float, default=1.0,
                        help="Rastgele kirpma alan orani alt siniri (or. 0.5); 1=kapali")
    parser.add_argument("--crop-prob", type=float, default=0.5)
    # cikarim / son-isleme
    parser.add_argument("--tta", action="store_true", help="Yatay cevirme TTA (val ayari+test)")
    parser.add_argument("--tune-postprocess", action="store_true",
                        help="Damar esigi + min bilesen alanini VAL'de ara, test'e uygula")
    parser.add_argument("--vein-threshold", type=float, default=None)
    parser.add_argument("--min-vein-area", type=int, default=0)
    # diger
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--previews", type=int, default=12)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    multiple = 32 if args.arch.startswith("smp") else 16
    if args.size < multiple or args.size % multiple:
        parser.error(f"size {multiple}'nin kati olmali (256/384/512 gibi).")
    if min(args.batch_size, args.epochs, args.patience, args.base_channels) < 1 or args.lr <= 0:
        parser.error("batch-size, epochs, patience, base-channels ve lr pozitif olmali.")
    if not (0 < args.val_fraction < 1 and 0 < args.test_fraction < 1 and
            args.val_fraction + args.test_fraction < 1):
        parser.error("val/test oranlari pozitif olmali ve toplamlari 1'den kucuk olmali.")
    if args.workers < 0 or args.previews < 0 or (args.test_only and args.check_only):
        parser.error("workers/previews negatif olamaz; test-only ve check-only birlikte olmaz.")
    if not (0.0 <= args.hflip_prob <= 1.0 and 0.0 <= args.vflip_prob <= 1.0):
        parser.error("flip olasiliklari 0 ile 1 arasinda olmali.")
    if args.rotation_deg < 0 or not (0.0 <= args.contrast_jitter < 1.0):
        parser.error("rotation-deg negatif olamaz; contrast-jitter 0 ile 1 arasinda olmali.")
    if not (0.05 <= args.scale_min <= 1.0) or not (0.0 <= args.ema < 1.0):
        parser.error("scale-min 0.05..1, ema 0..1 araliginda olmali.")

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

    if abs(args.ce_weight + args.tversky_weight + args.iou_weight - 1.0) > 1e-6:
        raise ValueError("ce-weight + tversky-weight + iou-weight toplami 1.0 olmali.")
    if args.tversky_alpha < 0 or args.tversky_beta < 0 or args.tversky_gamma <= 0:
        raise ValueError("Tversky alpha/beta negatif olamaz; gamma pozitif olmali.")
    if min(args.ce_bg, args.ce_arm, args.ce_vein,
           args.arm_loss_weight, args.vein_loss_weight) <= 0:
        raise ValueError("Loss class weight degerleri pozitif olmali.")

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
            parser.error("Bu output icinde onceki deney var. Yeni --output sec veya --test-only.")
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
                raise ValueError(f"{s} bolmesinde yeniden boyutlandirma sonrasi damar yok.")
        write_json(output / "data_check.json", report)
        write_csv(output / "splits.csv", rows, ["image", "mask", "group", "split"])
        write_json(output / "config.json", {**vars(args), "torch_version": str(torch.__version__),
                                           "class_names": CLASS_NAMES,
                                           "device_used": device_name})
        print(json.dumps({k: v for k, v in report.items()
                          if k not in {"unmatched_files", "duplicate_files", "conflict_files"}},
                         indent=2, ensure_ascii=False))
        if not args.groups_csv:
            print("UYARI: Kisi kimligi verilmedi; bolme goruntu bazli. Ayni kisinin goruntuleri "
                  "train ve test'e dagilabilir -> skor iyimser olur. --groups-csv kullan.")
        if args.check_only:
            print("Kontrol tamamlandi. Egitim icin YENI bir --output klasoru sec.")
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
    print(f"Cihaz: {device} | Model: {args.arch}"
          f"{' / ' + args.encoder if args.arch.startswith('smp') else ''} | "
          f"Parametre: {sum(p.numel() for p in model.parameters()):,} | Giris: 1x{args.size}^2")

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
                raise ValueError("Validation damar IoU tanimsiz; maskeleri kontrol et.")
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
                  f"lr={lr_now:.2e} | val damar Dice={fmt(val_scores['vein']['dice'])} "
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
                print(f"Early stopping: {args.patience} epoch boyunca val IoU iyilesmedi.")
                break
        plot_history(history, output)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model.load_state_dict(checkpoint["model_state"])
    print(f"En iyi epoch={checkpoint['epoch']}; val damar IoU="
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
    main()  # Windows DataLoader icin bu koruma gereklidir.
