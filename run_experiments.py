r"""Ablation runner: every experiment uses the SAME train/val/test split,
results are collected in experiments_summary.csv. Selection is based on VAL IoU;
the test column is for reporting only (never pick a model by looking at test!).

Usage (Windows):
    python run_experiments.py --data-root ".\damar_data\final_dataset" ^
        --runs ".\damar_data\runs\ablation" --only E1 E2 E3
    python run_experiments.py ... --seeds 42 7 123     # 3 repeats for stability
    python run_experiments.py ... --dry-run           # only print the commands
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "attention_unet_v2.py"

STRONG_AUG = ["--scale-min", "0.5", "--crop-prob", "0.6", "--rotation-deg", "15",
              "--brightness-jitter", "0.15", "--contrast-jitter", "0.15",
              "--gamma-jitter", "0.2", "--blur-prob", "0.2", "--noise-std", "0.02"]
LONG_TRAIN = ["--scheduler", "cosine", "--warmup-epochs", "3", "--ema", "0.99",
              "--epochs", "120", "--patience", "25"]
INFER = ["--tta", "--tune-postprocess"]

# Each experiment adds ONE change to the previous one -> shows what each step contributes.
EXPERIMENTS = {
    "E0_v1_baseline": ["--norm", "none"],                       # identical to the old code
    "E1_batchnorm":   ["--norm", "bn"],
    "E2_bn_aug":      ["--norm", "bn", *STRONG_AUG],
    "E3_bn_aug_long": ["--norm", "bn", *STRONG_AUG, *LONG_TRAIN],
    "E4_E3_infer":    ["--norm", "bn", *STRONG_AUG, *LONG_TRAIN, *INFER],
    "E5_E4_cldice":   ["--norm", "bn", *STRONG_AUG, *LONG_TRAIN, *INFER,
                       "--cldice-weight", "0.2"],
    # Pretrained encoder (pip install segmentation-models-pytorch). Higher lr.
    "E6_resnet34":    ["--arch", "smp_unet", "--encoder", "resnet34", "--scse",
                       "--lr", "3e-4", "--batch-size", "4", *STRONG_AUG, *LONG_TRAIN, *INFER],
    "E7_effb0_pi":    ["--arch", "smp_unet", "--encoder", "efficientnet-b0", "--scse",
                       "--lr", "3e-4", "--batch-size", "4", *STRONG_AUG, *LONG_TRAIN, *INFER],
    "E8_unetpp_r34":  ["--arch", "smp_unetpp", "--encoder", "resnet34", "--scse",
                       "--lr", "3e-4", "--batch-size", "4", *STRONG_AUG, *LONG_TRAIN, *INFER],
}


def best_val(run_dir):
    hist = run_dir / "training_history.csv"
    if not hist.exists():
        return {}
    with hist.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r["val_vein_iou"] or 0))
    return {"best_epoch": best["epoch"], "val_vein_iou": float(best["val_vein_iou"]),
            "val_vein_dice": float(best["val_vein_dice"]), "epochs_run": len(rows),
            "sec_per_epoch": round(sum(float(r["seconds"]) for r in rows) / len(rows), 1)}


def test_scores(run_dir):
    p = run_dir / "test_metrics.json"
    if not p.exists():
        return {}
    m = json.loads(p.read_text(encoding="utf-8"))
    return {"test_vein_iou": m["vein"]["iou"], "test_vein_dice": m["vein"]["dice"],
            "test_vein_precision": m["vein"]["precision"],
            "test_vein_recall": m["vein"]["recall"],
            "test_img_mean_vein_dice": m.get("per_image_mean_vein_dice"),
            "test_arm_iou": m["arm"]["iou"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs", default="runs/ablation")
    ap.add_argument("--splits", help="Existing splits.csv (created once if missing)")
    ap.add_argument("--groups-csv")
    ap.add_argument("--only", nargs="*", help="Experiment name prefixes, e.g. E0 E3 E6")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="Common arguments added to every experiment (put them last)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    runs = Path(args.runs).resolve()
    runs.mkdir(parents=True, exist_ok=True)
    common = ["--data-root", args.data_root, "--allow-unpaired", "--deduplicate",
              "--exclude-conflicts", "--workers", "0"]
    if args.groups_csv:
        common += ["--groups-csv", args.groups_csv]

    splits = Path(args.splits).resolve() if args.splits else runs / "_split" / "splits.csv"
    if not splits.exists():
        cmd = [sys.executable, str(TRAIN), *common, "--check-only",
               "--output", str(splits.parent)]
        print(" ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    selected = {k: v for k, v in EXPERIMENTS.items()
                if not args.only or any(k.startswith(p) for p in args.only)}
    summary = []
    for name, exp_args in selected.items():
        for seed in args.seeds:
            out = runs / f"{name}_s{seed}"
            if not (out / "test_metrics.json").exists():
                cmd = [sys.executable, str(TRAIN), *common, "--reuse-splits", str(splits),
                       "--seed", str(seed), *exp_args, *args.extra, "--output", str(out)]
                print("\n>>>", name, "seed", seed, "\n", " ".join(cmd))
                if args.dry_run:
                    continue
                if (out / "splits.csv").exists():
                    print(f"SKIPPED: {out} contains an unfinished experiment; delete/rename the folder.")
                else:
                    result = subprocess.run(cmd)
                    if result.returncode != 0:
                        print(f"ERROR: {name} seed {seed} failed (code {result.returncode}).")
            summary.append({"experiment": name, "seed": seed, **best_val(out), **test_scores(out)})

    if summary and not args.dry_run:
        fields = sorted({k for r in summary for k in r},
                        key=lambda k: (k not in ("experiment", "seed"), k))
        summary.sort(key=lambda r: -(r.get("val_vein_iou") or 0))
        out_csv = runs / "experiments_summary.csv"
        with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(summary)
        print(f"\nSummary (sorted by val IoU): {out_csv}")
        for r in summary:
            print(f"  {r['experiment']:18s} s{r['seed']:<4} val IoU={r.get('val_vein_iou', 'N/A')}"
                  f"  test IoU={r.get('test_vein_iou', 'N/A')}")


if __name__ == "__main__":
    main()
