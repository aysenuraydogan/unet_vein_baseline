# U-Net Vein Segmentation Training Script Documentation

This document is a code-level reference for the training pipeline implemented in `train_unet.py`. It explains the purpose of each section, the data flow, the model architecture, training logic, validation, and evaluation without modifying the original Python code.

## 1. Purpose of the script

This script trains a U-Net model for NIR (near-infrared) vein segmentation from image and mask pairs. The task is a semantic segmentation problem with three classes:

- 0 = background
- 1 = arm
- 2 = vein

The script performs the following:

- validates image and mask files in a dataset directory
- pairs images with corresponding masks by filename
- detects duplicate or conflicting data
- splits data into train/validation/test groups
- builds a custom U-Net model
- trains and validates the model
- evaluates the final test set and saves predictions/metrics
- logs results in output folders under `runs/`

The code is designed specifically for medical-style semantic segmentation, where masks are single-channel integer labels and the most important class is the vein class.

---

## 2. File and project context

The script belongs to a dataset workflow under the `damar_data` folder. It expects a dataset directory shaped like this:

- `preprocessed_images/` or configurable image folder
- `masks/` or configurable mask folder
- optional `groups.csv` for patient/session grouping
- output folder such as `runs/unet_baseline`

The script is configured to work from a fixed default dataset root:

- `DATA_ROOT = r"C:\Users\aysen\Desktop\data_set\final_dataset"`

This default is only used if the user does not pass `--data-root`.

---

## 3. Script-level configuration and constants

### 3.1 Global constants

The script defines:

- `DATA_ROOT`: default dataset directory
- `CLASS_NAMES = ["background", "arm", "vein"]`
- `EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}`

These values are used throughout the script for:

- validating file types
- labeling output metrics
- enforcing the expected class IDs in masks
- determining which image extensions are accepted

### 3.2 Reproducibility configuration

The `seed_everything(seed)` function sets all random sources to a fixed value:

- Python random
- NumPy random
- PyTorch CPU seed
- PyTorch CUDA seed if available
- `torch.backends.cudnn` deterministic and benchmark-disabled

This is important because model training and dataset shuffling must be reproducible across runs.

---

## 4. Utility functions for file and JSON output

### 4.1 CSV writing

`write_csv(path, rows, fields)` writes data rows into a CSV file using Python’s `csv.DictWriter`. It supports:

- unmatched file reports
- duplicate file reports
- conflict reports
- per-image evaluation metrics

### 4.2 JSON writing

`write_json(path, obj)` serializes Python objects into human-readable JSON with indentation and UTF-8 encoding.

This is used for output metrics such as:

- test metrics summary
- class-level confusion matrix information
- data report values

---

## 5. Dataset file discovery and pairing logic

### 5.1 Matching names across image and mask files

The function `matching_key(path)` strips common suffixes such as:

- `image`, `img`, `mask`, `label`, `seg`, `preprocessed`, `nir`

It normalizes names to lowercase and removes the suffix from the file stem. This allows file pairs such as:

- `sample_image.png` and `sample_mask.png`
- `sample.png` and `sample.png` in different folders

The goal is to find a common identifier for matching images to masks.

### 5.2 File indexing

`index_files(folder)` scans a directory recursively, collects valid image files, and maps each file’s key to its full path. If a duplicate key is found, it raises an error because it indicates ambiguous pairing.

This function is used separately for both image and mask directories.

### 5.3 Mask validation

`read_mask(path)` opens a mask image and enforces the expected label conventions.

Important validation:

- the mask must be single-channel (2D)
- valid pixel values are limited to 0, 1, and 2
- any other value is rejected
- palette or RGB masks are not accepted because they do not preserve the semantic class IDs directly

This is a critical safety check because the training pipeline assumes the mask is class-indexed, not colored.

---

## 6. Data pairing and dataset integrity checks

### 6.1 `collect_pairs()`

This is the main dataset validation and pairing routine.

It takes the dataset root and folder names for images and masks and performs the following:

- index image files
- index mask files
- compare shared keys
- report unmatched image or mask files
- optionally allow unpaired files with `--allow-unpaired`
- ensure there are at least 3 valid image-mask pairs
- verify class labels include the vein class
- detect duplicates and conflicting masks for the same underlying image
- optionally filter duplicates with `--deduplicate`
- optionally exclude conflicting masks with `--exclude-conflicts`
- compute class statistics from all valid masks

### 6.2 Unmatched data handling

When image and mask files do not match one-to-one, the script may stop or warn depending on the CLI flags:

- `--allow-unpaired` allows the pipeline to ignore unmatched files
- without it, the script raises an error

This ensures that the model is only trained on validated paired data.

### 6.3 Duplicate and conflict detection

The script hashes grayscale image content to detect duplicates. If the same image appears multiple times, it checks whether the associated masks are identical.

Cases the script handles:

- identical image + identical mask: duplicate file; can skip one copy if `--deduplicate`
- identical image + different masks: conflict; may halt or exclude depending on `--exclude-conflicts`

This is important because duplicate image captures across splits can leak information if not controlled.

### 6.4 Dataset report output

The function returns a `report` dictionary summarizing:

- total valid pairs
- how many images do not contain vein pixels
- per-class pixel counts
- percentages per class
- unmatched file counts
- duplicate files skipped
- conflicting masks excluded

This report is written to output files like:

- `unmatched_files.csv`
- `duplicate_files.csv`
- `conflicting_masks.csv`

---

## 7. Group-based splitting

### 7.1 `split_pairs(pairs, val_fraction, test_fraction, seed)`

The script does not randomly split all samples independently. Instead, it groups samples by a `group` field and then splits by group.

This is important because individual images from the same subject/session may otherwise appear in both training and validation/test sets. The script expects either:

- `groups.csv` with `image,group` columns, or
- default grouping by the file key if no CSV is provided

The function:

- gathers all group names
- shuffles them with a deterministic random seed
- selects validation and test groups based on fractions
- assigns each sample row a `split` label: `train`, `val`, or `test`

The function raises an error if the dataset does not have enough distinct groups to support all three partitions.

---

## 8. Dataset class and image preprocessing

### 8.1 `VeinDataset`

This is a custom PyTorch dataset class.

For each sample row, the class does the following:

- reads the corresponding image
- converts the image to grayscale (`L` mode)
- resizes it to the configured target size using bilinear interpolation
- reads the label mask and resizes it with nearest-neighbor interpolation to preserve discrete class labels
- optionally mirrors both image and mask horizontally for augmentation
- converts image pixels to a normalized float tensor in `[0,1]`
- converts the mask to a long integer tensor for cross-entropy loss

This is a standard segmentation setup: inputs are normalized 2D grayscale images, and targets remain integer class IDs.

### 8.2 Augmentation

The augmentation is simple:

- a 50% chance of horizontal mirroring

This introduces some variation without creating complex transforms.

---

## 9. Model architecture: U-Net

### 9.1 `DoubleConv`

This is a building block used in the encoder and decoder.

It contains:

- `Conv2d` with kernel size 3 and padding 1
- `ReLU`
- second `Conv2d` with same kernel and padding
- second `ReLU`

This creates a lightweight residual-style block without explicit skip/residual connection, but repeated convolution layers are used as the core network primitive.

### 9.2 `UNet`

This class implements a standard encoder-decoder U-Net with skip connections.

The design is:

- encoder path: 5 stages with channel widths `base, 2*base, 4*base, 8*base, 16*base`
- pooling layers between encoder blocks
- decoder path with transposed convolution upsampling
- concatenation of encoder skip features with decoder features
- final `1x1` convolution to produce 3 output channels

The model returns logits with shape `[batch_size, 3, H, W]`.

The comment in the code states:

- `4 pooling + 4 skip`
- default base channels are `64`/`128`/`256`/`512`/`1024`

This architecture is intentionally simple and does not use a pretrained encoder or attention mechanism.

---

## 10. Loss function and segmentation metrics

### 10.1 `segmentation_loss(logits, target)`

This function combines two terms:

1. cross-entropy loss
2. soft dice loss for the non-background classes

The calculation is:

- `ce = F.cross_entropy(logits, target)`
- probabilities are obtained via softmax
- one-hot encoding is built for ground-truth labels
- soft dice is computed across foreground classes (class 1 and class 2)
- the loss is `ce + (1 - mean_soft_dice_across_foreground_classes)`

The code intentionally excludes the background class from the Dice term so the model focuses more on the arm and vein regions.

This is a practical compromise for segmentation tasks where the background dominates the image and can otherwise reduce the importance of foreground learning.

### 10.2 `confusion_matrix(pred, target)`

This function creates a 3x3 confusion matrix between true and predicted classes. It aggregates values for:

- true class on rows
- predicted class on columns

Rows and columns use the order `background`, `arm`, `vein`. For example, the
cell in the `vein` row and `arm` column counts pixels whose true class is vein
but which the model predicted as arm. Diagonal cells are correct predictions;
off-diagonal cells show which classes were confused. The test JSON matrix
`confusion_matrix_rows_true_columns_pred` aggregates pixel counts across the
whole test set. A separate per-image matrix is used to calculate that image's
scores in `test_per_image.csv`.

This is used to compute classwise segmentation metrics.

### 10.3 `scores_from_confusion(cm)`

This function converts a confusion matrix into metric values:

- Dice score
- IoU score
- precision
- recall
- true positives
- false positives
- false negatives

For each class, that class is treated as positive and all other classes as
negative. The diagonal cell is TP; the other cells in that class's column sum
to FP, and the other cells in its row sum to FN. The formulas are:

- Dice = `2 * TP / (2 * TP + FP + FN)`
- IoU = `TP / (TP + FP + FN)`
- Precision = `TP / (TP + FP)`
- Recall = `TP / (TP + FN)`

The script computes metrics for all classes and also creates foreground mean
metrics across the non-background classes. A metric is returned as `None` when
its denominator is zero rather than forcing a meaningless value.

---

## 11. Training loop and validation logic

### 11.1 `run_epoch(model, loader, device, optimizer=None, scaler=None)`

This function runs one pass over a DataLoader.

Behavior depends on whether an optimizer is provided:

- with optimizer: training mode
- without optimizer: evaluation/validation mode

During the loop:

- logits are produced by the model
- the segmentation loss is computed
- if training, gradients are backpropagated
- optimizer step and scaler update are performed with mixed precision (`torch.autocast` on CUDA)
- confusion matrices are accumulated
- loss is averaged by sample count
- a summary of validation or training metrics is returned

A check ensures that the loss remains finite. If the loss becomes NaN or Inf, the function raises an error rather than silently continuing.

This helps avoid training collapse and bad data conditions.

---

## 12. Formatting and plotting utilities

### 12.1 `fmt(value)`

This helper converts metric values to a display-friendly format:

- `N/A` if the value is `None`
- otherwise 4 decimal places

### 12.2 `plot_history(history, output)`

This function creates a matplotlib chart of training history for:

- loss
- vein Dice
- vein IoU

It plots training and validation curves and saves the result to:

- `training_curves.png`

The output folder is selected from the run configuration.

---

## 13. Test evaluation and prediction export

### 13.1 `evaluate_test(model, loader, device, output, previews)`

This function performs final evaluation on the test set.

For each test sample, it:

- runs inference on the model
- computes the test loss
- generates predicted labels with `argmax`
- computes confusion matrix metrics for that image
- stores per-image metric information
- saves each predicted mask as an image file in `test_predictions/`
- optionally creates preview images showing input, ground truth, prediction, and vein overlay

It writes:

- `test_metrics.json`
- `test_per_image.csv`

The JSON output includes:

- per-class Dice, IoU, precision, and recall
- foreground mean metrics
- loss
- test image count
- confusion matrix (`confusion_matrix_rows_true_columns_pred`; true classes in rows, predicted classes in columns)
- aggregation type
- output resolution
- policy for absent classes

### 13.2 Preview generation

The preview plot combines four panels:

1. input image
2. ground-truth segmentation
3. model prediction
4. predicted vein overlay on the grayscale image

This is useful for visually assessing whether the model is detecting veins in the correct spatial areas.

---

## 14. Command-line entry point and execution flow

The script uses Python’s `argparse` module and exposes a large number of training and data validation options.

### 14.1 Main CLI arguments

Key arguments include:

- `--data-root`: dataset root path
- `--image-folder`: image directory name inside the dataset
- `--mask-folder`: mask directory name inside the dataset
- `--output`: output folder for saved artifacts
- `--groups-csv`: optional group membership file
- `--allow-unpaired`: ignore unmatched images/masks
- `--deduplicate`: skip duplicate image-mask copies
- `--exclude-conflicts`: exclude conflicting mask groups
- `--val-fraction`: validation split fraction
- `--test-fraction`: test split fraction
- `--size`: image size for training
- `--base-channels`: U-Net base width
- `--batch-size`: batch size
- `--epochs`: number of training epochs
- `--patience`: early stopping patience
- `--lr`: learning rate
- `--seed`: random seed
- `--workers`: DataLoader workers
- `--previews`: number of preview plots
- `--device`: `auto`, `cpu`, or `cuda`
- `--check-only`: run validation and split check without training
- `--test-only`: evaluate with a saved model checkpoint

### 14.2 Validation of arguments

The main function validates that:

- image size is at least 16 and divisible by 16
- batch size, epochs, patience, base channels, and learning rate are valid positive values
- validation and test fractions are positive and sum to less than 1
- workers and previews are not negative
- `--check-only` and `--test-only` are not used together

This prevents invalid model training and dataset split configurations.

---

## 15. Execution stages in `main()`

The `main()` function performs the following stages sequentially:

### Stage 1: Seed and device setup

- sets all random seeds
- identifies the device (`cuda` if available, otherwise `cpu`)
- checks GPU availability when CUDA is requested

### Stage 2: Checkpoint handling

- sets the checkpoint path to `output / "best_model.pt"`
- if `--test-only` is selected, loads the checkpoint and restores the original configuration and split rows
- otherwise, it prepares a fresh dataset split and training run

### Stage 3: Data discovery and validation

- uses `collect_pairs()` to scan the dataset, validate masks, detect duplicates, and build valid pairs
- writes CSV files for unmatched, duplicate, and conflicting entries
- raises errors when the dataset is invalid

### Stage 4: Split and dataset creation

- creates train/val/test partitions with `split_pairs()`
- builds `VeinDataset` loaders for train, validation, and test sets

### Stage 5: Model creation and training

- creates the `UNet` model with the requested base channels
- moves the model to the selected device
- trains for multiple epochs with early stopping logic
- stores best checkpoint based on validation scores

### Stage 6: Save metrics and plots

- writes training history into JSON or CSV if used by the project flow
- saves validation curves
- writes the best model checkpoint

### Stage 7: Test evaluation

- loads the best model
- evaluates on test set
- writes test metrics and PNG previews
- prints final results to the console

---

## 16. Typical training workflow

### Choosing the correct data root

`--data-root` must point to the dataset's parent folder: the folder that contains both the image folder and the mask folder. It should not point directly to `preprocessed_images` or to `masks`.

In this workspace, the dataset folder is:

```text
C:\Users\aysen\Desktop\unet_vein_baseline\damar_data\final_dataset
```

It contains `preprocessed_images/` and `masks/`, matching the script's default `--image-folder` and `--mask-folder`. Run this from PowerShell:

```powershell
& "C:\Users\aysen\AppData\Local\Python\pythoncore-3.14-64\python.exe" `
  "C:\Users\aysen\Desktop\unet_vein_baseline\damar_data\train_unet.py" `
  --data-root "C:\Users\aysen\Desktop\unet_vein_baseline\damar_data\final_dataset"
```

The same command can be entered on one line:

```powershell
& "C:\Users\aysen\AppData\Local\Python\pythoncore-3.14-64\python.exe" "C:\Users\aysen\Desktop\unet_vein_baseline\damar_data\train_unet.py" --data-root "C:\Users\aysen\Desktop\unet_vein_baseline\damar_data\final_dataset"
```

To locate a data root for another dataset, find the directory that contains the image and mask subdirectories. For example, if the folders are `my_dataset\nir_images` and `my_dataset\masks`, use `my_dataset` as `--data-root`, and pass `--image-folder nir_images` because the script's default image folder is `preprocessed_images`:

```powershell
python .\train_unet.py --data-root "C:\path\to\my_dataset" --image-folder "nir_images" --mask-folder "masks"
```

The error `Veri klasoru bulunamadi` means the path given by `--data-root` (or the hard-coded `DATA_ROOT` when the option is omitted) does not exist. You can check the proposed path in PowerShell with:

```powershell
Test-Path "C:\Users\aysen\Desktop\unet_vein_baseline\damar_data\final_dataset"
```

If this prints `True`, the root directory exists. If it prints `False`, correct the path or move the dataset there. The script will next check that the configured image and mask subdirectories exist and contain matching files.

A typical launch command looks like this:

```bash
python train_unet.py --data-root "C:/.../final_dataset"
```

More explicit training options:

```bash
python train_unet.py \
  --data-root "C:/.../final_dataset" \
  --image-folder "preprocessed_images" \
  --mask-folder "masks" \
  --output "runs/unet_baseline" \
  --batch-size 2 \
  --epochs 50 \
  --size 512 \
  --base-channels 64 \
  --seed 42
```

### Check-only mode

```bash
python train_unet.py --data-root "C:/.../final_dataset" --check-only
```

This performs dataset validation and split planning without training.

### Test-only mode

```bash
python train_unet.py --output "runs/unet_baseline" --test-only
```

This loads the saved checkpoint and reruns evaluation on the stored split.

---

## 17. Important implementation notes and caveats

### 17.1 Strict mask assumptions

The code is intentionally strict about the mask format. The script will fail if masks are:

- RGB
- palette-based PNGs without correct conversion
- multi-channel labels
- using class IDs outside 0, 1, 2

This strictness is useful for preventing silent label corruption.

### 17.2 Background dominance

Because the background usually occupies most of the image, the loss function is designed to prioritize arm and vein performance. This is reflected in the Dice formulation and the weighting strategy.

### 17.3 Group-aware splitting

The use of group-based splitting is a strong design choice for medical/biometric data, where samples from the same subject should not leak across train and test sets.

### 17.4 Single-purpose training setup

The model is intentionally simple and does not include:

- pretrained encoders
- transformer blocks
- attention modules
- advanced augmentation pipelines

This keeps the script easy to understand and suitable as a baseline segmentation model.

---

## 18. Summary of the complete code flow

The end-to-end process is:

1. configure seed and device
2. validate dataset folder
3. match image/mask pairs
4. detect duplicates/conflicts
5. split data by group
6. create PyTorch datasets and loaders
7. define the U-Net model
8. compute combined loss and segmentation metrics
9. train and validate across epochs
10. save best checkpoint and curves
11. evaluate on the held-out test set
12. export predictions and metrics

This script is a full baseline segmentation pipeline for medical NIR vein segmentation and is structured as a compact but complete training and evaluation workflow.

---

## 19. Section-by-section code comments summary

The original code is already organized into function-level sections. The most important conceptual comments are:

- dataset validation and pairing logic
- mask class enforcement
- duplicate/conflict detection
- image normalization and resizing
- U-Net encoder/decoder structure
- cross-entropy + Dice loss
- confusion matrix metric extraction
- training loop and evaluation loop
- checkpoint-based test-only mode
- CLI execution and run orchestration

These sections make the script easy to follow for a baseline segmentation project, even without additional inline comments.

---

## 20. Final note

This document is intended as a human-readable companion to `train_unet.py`. It does not alter the script itself; it only organizes the logic into documentation sections and explains the behavior of each part of the code.
