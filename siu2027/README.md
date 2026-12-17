# SİU 2027: Illumination-robust NIR vein segmentation

Consistency-based training for vein segmentation that stays reliable when illumination and
image quality change. All experiments use the public CUBITAL dataset, the MobileNetV2-Attention
U-Net from `../mobileattention.py` (1.95M parameters) and the same person-level split
(`splits_person_mobile_v2.csv`, 1412 / 302 / 302 images; both arms of a subject stay in one split).

```text
L_total = L_seg + λ · L_consistency (+ β · L_clDice, optional)
L_seg   = 0.3 · weighted CE + 0.5 · Focal Tversky + 0.2 · soft IoU   (unchanged from mobileattention.py)
L_cons  = vein-weighted symmetric KL between a weakly and a strongly perturbed view of the same image
```

## Files

| File | Purpose |
|---|---|
| `prepare_cubital512.py` | CUBITAL `final_dataset` (1920×1080) → 512×512, same interpolation as the training scripts |
| `photometric.py` | All perturbations in one place: training augmentation and the fixed-severity benchmark corruptions |
| `robust_vein.py` | Training (`--mode base / photo / pair / consist`) and the robustness benchmark (`robust`) |
| `analyze.py` | Mean ± std tables over seeds, LaTeX table, person-level Wilcoxon test, figures |
| `eval_extra.py` | Evaluation only: 5 new unseen corruptions, ACF-region Dice, test-time pre-processing baselines |
| `eval_reliability.py` | Evaluation only: disagreement-based failure detection and frequency sensitivity |
| `calib_flatfield.py` | Device calibration from person-free flat-field captures (LED field, Poisson-Gauss noise) |
| `SIU2027_robust_vein.ipynb` | Colab notebook that runs everything (`overnight.py`, `extra_cell.py`, `reliab_cell.py` are its queued cells) |
| `results/` | Summary tables and the robustness-curve figure |

## Experiments

| Run | Training |
|---|---|
| M2 `base` | mild brightness/contrast augmentation (±10%) |
| M3 `photo` | half of the samples get strong photometric perturbation |
| M4 `pair` | weak + strong view of every image, segmentation loss on both, no consistency term |
| M5 `consist` | M4 + vein-weighted consistency loss (proposed) |
| M5b | M5 + half of the strong views re-processed from the raw NIR image with random CLAHE (seed 42 only) |

M4 and M5 differ only in the consistency term, so their comparison isolates the method's effect.

```bash
python siu2027/prepare_cubital512.py /path/to/final_dataset /path/to/cubital512
cp siu2027/splits_person_mobile_v2.csv /path/to/cubital512/
python siu2027/robust_vein.py train --data-root /path/to/cubital512 --mode consist --output runs/M5_consist_s42 --seed 42
python siu2027/robust_vein.py robust --data-root /path/to/cubital512 --checkpoint runs/M5_consist_s42/best_model.pt --output runs/M5_consist_s42/robust
```

## Results (test set, 302 images, 3 seeds: mean ± std)

| Model | Clean Dice | Corrupted Dice (seen) | Corrupted Dice (unseen) | Worst case | Stability |
|---|---|---|---|---|---|
| M2 base | 0.679 ± 0.004 | 0.510 ± 0.024 | 0.512 ± 0.015 | 0.014 ± 0.022 | 0.615 ± 0.022 |
| M3 strong aug. | 0.678 ± 0.002 | 0.638 ± 0.003 | 0.565 ± 0.016 | 0.231 ± 0.050 | 0.790 ± 0.002 |
| M4 two views | 0.679 ± 0.003 | 0.642 ± 0.003 | 0.584 ± 0.004 | 0.321 ± 0.008 | 0.797 ± 0.004 |
| M5 consistency | 0.682 ± 0.001 | 0.651 ± 0.002 | 0.588 ± 0.008 | 0.304 ± 0.031 | 0.821 ± 0.004 |

Seed-matched M5 − M4: positive in every seed for the 30 original corruptions (+0.008),
sensor noise (+0.015), over-exposure (+0.021), the combined low-cost-device condition (+0.017)
and band-limited noise at 64–128 cycles/image (+0.092). Person-level Wilcoxon M5 vs M4:
p ≤ 0.0024 in all three seeds. No gain on blur-type corruptions (Gaussian, defocus), where the
improvement comes from two-view training. Test-time contrast stretching or re-applied CLAHE does
not rescue the baseline. Motion blur remains unsolved for all models (Dice < 0.32).

Vein Dice is reported for the vein class only with a person-level split, so the numbers are not
directly comparable with those in the CUBITAL paper.
