# NIR Vein Segmentation with U-Net

Graduation project: semantic segmentation of forearm veins in near-infrared (NIR) images.
Each pixel is classified as **background**, **arm** or **vein**.

This repository contains **training code only**. The dataset and trained weights are not included.
The code trains a model on your images, saves the best weights and reports Dice/IoU on
held-out test images that were never used for training.

## Scripts

| File | Description |
|---|---|
| `train_unet.py` | Standard same-padding U-Net baseline (CrossEntropy + soft Dice) |
| `attention_unet.py` | U-Net with attention-gated skip connections |
| `attention_unet_tversky.py` | Attention U-Net trained with weighted CE + Focal Tversky + Soft IoU |
| `attention_unet_v2.py` | v2: normalization, pretrained encoders (smp), augmentation, clDice, EMA, TTA, post-processing |
| `mobileattention.py` | Lightweight MobileNetV2 encoder + attention U-Net decoder |
| `run_experiments.py` | Ablation runner: every experiment uses the same train/val/test split |
| `predict_captures.py` | Pseudo-label prediction for our own Raspberry Pi camera captures |
| `train_unet_documentation.md` | Detailed documentation of `train_unet.py` |
| `siu2027/` | SİU 2027 study: consistency-based illumination-robust training, corruption benchmark and results ([README](siu2027/README.md)) |

## 1. Expected data

```text
final_dataset/
  preprocessed_images/
    sample_001.png
    sample_002.png
  masks/
    sample_001.png
    sample_002.png
  nir_images/                # raw images; optional
```

An image and its mask must share the same file stem; the extension may differ.
Common suffixes such as `sample_001_image.png` / `sample_001_mask.png` are matched as well.
The code stops on missing pairs, duplicate names, or differently named copies of the same
image; files are never skipped silently. File stems must be unique, even across subfolders.

**Mask classes:** 0 = background, 1 = arm (arm pixels that are not vein), 2 = vein.
Masks must be single-channel and contain only the values 0/1/2. Palette PNGs are accepted;
it is normal for them to look dark in an image viewer. RGB-colored or 0/255 binary masks
are not converted automatically. No CLAHE/blur, normalization or `/255` is applied to masks.
Masks are resized with nearest-neighbor interpolation so the class IDs are preserved.

Images are converted to 8-bit grayscale and normalized to 0..1.
The input is **1 x 512 x 512**; the output is a **3 x 512 x 512** logit map.
The three output classes are unrelated to RGB input channels. The final mask is taken with argmax.
Images are resized directly to 512x512, so images with a different aspect ratio may be
stretched; use the same method in all experiments.

## 2. Setup (Windows / VS Code terminal)

A separate environment is recommended:

```powershell
conda create -n vein_unet python=3.11 -y
conda activate vein_unet
python -m pip install torch torchvision numpy pillow tqdm matplotlib pandas scipy opencv-python
```

`segmentation-models-pytorch` is only needed for the pretrained-encoder options in
`attention_unet_v2.py`. Training also runs on CPU. If you have an NVIDIA GPU, use the
[official PyTorch install selector](https://pytorch.org/get-started/locally/) to get a CUDA build.

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## 3. Check the data first

Replace the path below with the path of your `final_dataset` folder.

```powershell
python train_unet.py --data-root "C:\path\to\final_dataset" --check-only --output "runs\data_check"
```

This checks image/mask pairing, mask values, sizes, duplicates, class distribution and the
splits. It does not train. Masks without veins are kept as negative samples; every split must
still contain samples with veins.

## 4. Train, save the best model and test

```powershell
python train_unet.py --data-root "C:\path\to\final_dataset" --output "runs\unet_baseline"
```

One command runs the whole pipeline. If you set the `DATA_ROOT` constant to your own path,
you can also start it with VS Code's Run Python File.

Defaults:

| Setting | Value |
|---|---|
| Architecture | 4-level standard U-Net, no attention / pretrained encoder |
| Channels | 64, 128, 256, 512, 1024 |
| Convolution | 3x3, padding=1, ReLU; two convolutions per block |
| Down / up | MaxPool2d / ConvTranspose2d; skip concatenation |
| Train / validation / test | about 70% / 15% / 15% |
| Random seed | 42 |
| Size | 512 x 512 |
| Batch size | 2 |
| Max epochs | 50 |
| Optimizer / LR | Adam / 0.0001 |
| Loss | CrossEntropy + foreground soft Dice loss |
| Augmentation | 50% horizontal flip on train only, applied to image and mask together |
| Model selection | highest validation vein Dice |
| Early stopping | stops after 10 epochs without improvement |
| Device | GPU if CUDA is available, otherwise CPU |

This is a **same-padding U-Net** adaptation instead of the cropped valid convolutions of the
original paper, so input and output sizes match. No batch normalization is added.
Mixed precision is used on CUDA, float32 on CPU. The loss averages the arm and vein soft Dice;
background is excluded from the Dice loss. Test/validation scores use discrete argmax masks.

To try the raw NIR images, choose a new experiment folder:

```powershell
python train_unet.py --data-root "C:\path\to\final_dataset" --image-folder nir_images --output "runs\unet_raw"
```

The code does not re-apply CLAHE or Gaussian blur. `preprocessed_images` are assumed to be
already processed; with `nir_images` only grayscale conversion, resizing and /255 are applied.
Use the same data/groups, seed and split fractions in both experiments.

## 5. Images of the same person: avoid data leakage

The default split is **per image**. If a person has several images, having them in both train
and test makes generalization to new people look better than it is.
Create a `groups.csv` with real person IDs:

```csv
image,group
sample_001.png,person_01
sample_002.png,person_01
sample_003.png,person_02
```

The CSV must cover every image. If all images come from one person, a person-level
generalization test is not possible. At least 3 groups are required; a meaningful evaluation
needs more independent people. Do not guess IDs from file names.

```powershell
python train_unet.py --data-root "C:\path\to\final_dataset" --groups-csv "groups.csv" --output "runs\unet_subject_split"
```

Fractions are applied to the number of groups, so with groups of different sizes the image
split will not be exactly 70/15/15. All images of a group stay in the same split.

## 6. Outputs

| File | Contents |
|---|---|
| `best_model.pt` | Weights with the best validation vein Dice, architecture settings, fixed split list |
| `test_metrics.json` | Main test results; Dice/IoU/precision/recall and TP/FP/FN per class |
| `test_per_image.csv` | Dice/IoU/precision/recall for each test image |
| `training_history.csv` | Per-epoch train/validation loss and vein Dice/IoU/precision/recall |
| `training_curves.png` | Loss, vein Dice, IoU, precision and recall plots |
| `splits.csv` | Which image went to train/val/test |
| `data_check.json` | Check summary, class distribution, split counts |
| `config.json` | Experiment settings and PyTorch version |
| `test_predictions/` | All predicted test masks and side-by-side previews of the first 12 samples |

**Main score:** `vein.dice` and `vein.iou` in `test_metrics.json`.
Closer to 1 means better agreement, closer to 0 means worse.

### Confusion matrix

`confusion_matrix_rows_true_columns_pred` in `test_metrics.json` has ground-truth labels in
rows and predictions in columns, in the order `background`, `arm`, `vein`. For example, the
cell at row `vein`, column `arm` counts pixels that are actually vein but were predicted as arm.
Diagonal cells are correctly classified pixels; off-diagonal cells are confusions.

Per-class evaluation treats that class as positive and the others as negative. For vein, the
diagonal cell is TP, the rest of the vein column is FP and the rest of the vein row is FN.
The matrix sums pixel counts over all test images; the same matrix for a single image is used
for the scores in `test_per_image.csv`.

- TP: vein pixels predicted as vein.
- FP: non-vein pixels predicted as vein.
- FN: vein pixels the model missed.
- Dice = 2TP / (2TP + FP + FN).
- IoU = TP / (TP + FP + FN).
- Precision = TP / (TP + FP): how many vein predictions are correct.
- Recall = TP / (TP + FN): how many real vein pixels were found.

Main scores are computed from TP/FP/FN over all test pixels, not as the mean of per-image
scores, so images with large vein areas weigh more; check the CSV as well. If a metric's
denominator is zero, the score is written as `null`/empty rather than 1. Classes are evaluated
separately; `foreground_mean_*` covers arm and vein. A high background score must not be used
in place of vein performance. Scores are computed at the chosen 512x512 resolution, not the
original resolution.

Predicted masks are saved as 0/1/2 PNGs and may look almost black in an image viewer.
The `_preview.png` files are colored images for inspection.

## 7. Re-test a saved model

```powershell
python train_unet.py --data-root ".\final_dataset" --output ".\runs\unet_baseline" --test-only
```

The test list and architecture/size settings stored in the checkpoint are reused; no new split
is made. The data folder may be moved, but the relative paths and file contents inside it must
stay the same. This option is not a general inference command for new datasets.

## 8. Memory / speed

If you run out of GPU memory, try `--batch-size 1` first. A 512x512, 64-channel U-Net can be
slow on CPU. For a quick smoke test:

```powershell
python train_unet.py --data-root "C:\path\to\final_dataset" --size 256 --base-channels 32 --batch-size 1 --epochs 2 --output "runs\smoke_local"
```

This changes the model width and resolution, so it is not the same experiment as the 512x512
baseline, and two-epoch results say nothing about final performance. Use a new `--output` for
every experiment; the code never silently overwrites a previous model. Tune settings on
validation and keep the test set for the final evaluation only.

Reference: [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
