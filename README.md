# AI-Assisted-Bone-Fracture-Detection-and-Localization-from-Musculoskeletal-X-Rays
This project builds and evaluates a two-stage fracture screening prototype on the public FracAtlas dataset. An ensemble of ResNet50 and EfficientNet-B0 classifies each X ray as fractured or normal, a YOLOv8s detector suggests fracture regions, Grad-CAM heatmaps show where classifier looked, and a Streamlit web application ties the parts together
Explainable, uncertainty-aware deep learning on the FracAtlas dataset.


> **Research prototype, not a medical device.** It must not be used for clinical decisions.

## What it does

1. **Classification:** fractured vs. normal, with an ensemble of ResNet50 and EfficientNet-B0 (320 px, mean probability).
2. **Localization:** a YOLOv8s detector trained on fractured images only, drawing candidate boxes.
3. **Explainability:** Grad-CAM / Grad-CAM++ heat-maps.
4. **Uncertainty:** standard deviation over 2 models x (original + flip), plus calibration (ECE) and risk-coverage analysis.
5. **Robustness:** evaluation under noise, blur and JPEG compression, with a robust training recipe.
6. **Streamlit app** that combines all of the above for one image.

## Data and a leakage finding

[FracAtlas](https://figshare.com/articles/dataset/The_dataset/22363012) (CC BY 4.0): 4,083 images, 717 fractured. Not included in this repo; download it yourself.

- After MD5 de-duplication: 4,068 images (713 fractured).
- An NCC audit (64x64 grayscale, NCC >= 0.95) found **60 of 611 test images (9.8%) near-duplicated** training images in the first random split.
- All final numbers below use a **group-aware split** (3,698 groups, largest 38): train 2,862 (503 fractured), val 611 (102), test 595 (108). The split is in `results/leakage_audit/split_grouped.csv`.

## Results (group-aware test set, n = 595, 108 fractured)

Threshold = highest value that keeps >= 85% recall on validation. 95% CIs from 1,000-sample percentile bootstrap. Seed 42.

| Model | ROC-AUC | Recall | Precision |
|---|---|---|---|
| Baseline ensemble | 0.918 [0.890-0.944] | 0.907 | 0.434 |
| Robust ensemble | 0.904 | 0.861 | 0.489 |

Robustness (ROC-AUC): under Gaussian noise (s=15) the baseline drops to **0.729** while the robust recipe holds **0.907**. Blur (r=2): 0.903 vs 0.920. JPEG (q=15): 0.899 vs 0.921.

Detector (YOLOv8s, fractured-focused, old split): mAP@0.5 = 0.49, mAP@0.5:0.95 = 0.21, 58% hit rate at conf 0.21.

Full tables: `results/`. Full write-up: `docs/Major_Project_Report_Expanded.pdf` / `.docx`.

## Limitations (please read)

- **No external validation.** `notebooks/08_external_validation_template.ipynb` is written but has not been run.
- **Modest precision** (about 0.43-0.49 at the high-recall operating point); many false alarms.
- **The detector is weak** and was not retrained on the grouped split (the attempt in `notebooks/archive/04c_*` was abandoned).
- **Possible implant shortcut:** the classifier may partly use hardware/implants rather than fracture signal.
- **Small test set** (108 fractured), **no patient IDs** (groups are image-similarity based), **single seed**.
- **No segmentation.** Despite the broader original idea, this repo does detection (boxes) only.

## Repository layout

```
notebooks/   01 setup -> 02 train -> 03 ensemble/CI/Grad-CAM -> 04 YOLO -> 05 error analysis
             -> 06 leakage audit -> 07 grouped retrain -> 08 external validation (template)
             archive/ = superseded experiments
app/         Streamlit demo (app.py)
results/     small csv/json/png outputs only
docs/        project report (docx + pdf)
scripts/     explore_data.py
```
