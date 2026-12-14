"""Kendi Pi kamera goruntulerimiz icin CUBITAL modeliyle maske tahmini (pseudo-label).

Kullanim (unet_vein_baseline klasorunde):
    python predict_captures.py
    python predict_captures.py --captures captures_clahe4 --out captures_tahmin \
        --model damar_data/runs/attention_unet_tversky/best_model.pt

On isleme, CUBITAL'in preprocessed_images klasoruyle ayni olacak sekilde:
  gri -> TAM KARE (1280x720, kirpma yok) uzerinde CLAHE clip=3, tile=8x8
  -> 90 derece saat yonunde dondur (kol yatay olsun, CUBITAL'deki gibi)
  -> 512x512 (esneterek) -> /255 -> model -> argmax -> geri dondur -> orijinal boyut.

Ciktilar (dosya adlari = klasor adi, train_unet.py eslestirmesine uygun):
  <out>/preprocessed_images/<ad>.png   CLAHE3 uygulanmis tam kare (egitime girecek goruntu)
  <out>/masks/<ad>.png                 0=arka plan, 1=kol, 2=damar (tek kanal, ham deger)
  <out>/masks_gorunur/<ad>.png         ayni maske 0/120/255 (gozle bakmak icin)
  <out>/overlay/<ad>.jpg               yesil=kol, kirmizi=damar
Maskeler TAHMINDIR: CVAT/Label Studio vb. ile duzeltmeden egitime koymayin.
"""
import argparse, glob, os
import numpy as np, cv2, torch

import attention_unet_tversky as atu   # ayni klasordeki model tanimi


def preprocess(bgr_or_gray):
    g = bgr_or_gray if bgr_or_gray.ndim == 2 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)


def predict(model, pre, device, rotate=True):
    h, w = pre.shape
    x = cv2.rotate(pre, cv2.ROTATE_90_CLOCKWISE) if rotate else pre
    x = cv2.resize(x, (512, 512), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(x.astype(np.float32) / 255.0)[None, None].to(device)
    with torch.no_grad():
        prob = torch.softmax(model(t), 1)[0].cpu().numpy()
    lab = prob.argmax(0).astype(np.uint8)
    if rotate:
        lab = cv2.rotate(lab, cv2.ROTATE_90_COUNTERCLOCKWISE)
        pv = cv2.rotate(prob[2], cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        pv = prob[2]
    lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
    pv = cv2.resize(pv, (w, h), interpolation=cv2.INTER_LINEAR)
    return lab, pv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", default="captures_clahe4")
    ap.add_argument("--out", default="captures_tahmin")
    ap.add_argument("--model", default=os.path.join("damar_data", "runs", "attention_unet_tversky", "best_model.pt"))
    ap.add_argument("--no-rotate", action="store_true", help="kol zaten yataysa")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.model, map_location=device, weights_only=False)
    model = atu.AttentionUNet(base=64).to(device)
    model.load_state_dict(ck["model_state"]); model.eval()

    for sub in ("preprocessed_images", "masks", "masks_gorunur", "overlay"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)

    files = sorted(glob.glob(os.path.join(a.captures, "*", "original.png")))
    for f in files:
        name = os.path.basename(os.path.dirname(f))
        pre = preprocess(cv2.imread(f))
        lab, pv = predict(model, pre, device, rotate=not a.no_rotate)
        cv2.imwrite(os.path.join(a.out, "preprocessed_images", name + ".png"), pre)
        cv2.imwrite(os.path.join(a.out, "masks", name + ".png"), lab)
        cv2.imwrite(os.path.join(a.out, "masks_gorunur", name + ".png"), (lab.astype(np.uint16) * 127).clip(0, 255).astype(np.uint8))
        ov = cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)
        ov[lab == 1] = (0.7 * ov[lab == 1] + 0.3 * np.array([0, 160, 0])).astype(np.uint8)
        ov[lab == 2] = (0, 0, 255)
        cv2.imwrite(os.path.join(a.out, "overlay", name + ".jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{name}: kol %{100*(lab==1).mean():.1f}  damar %{100*(lab==2).mean():.2f}  maxP(damar)={pv.max():.2f}")
    print(f"{len(files)} goruntu -> {a.out}")


if __name__ == "__main__":
    main()
