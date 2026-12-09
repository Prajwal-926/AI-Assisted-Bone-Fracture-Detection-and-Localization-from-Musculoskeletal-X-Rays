"""
Publication-Grade Evaluation Pipeline for FracAtlas Bone Fracture Detection
Generates:
  1. Leak-free grouped splits using perceptual hashing (dHash) + multiscan clustering
  2. Ablation table (ResNet50 vs EfficientNet-B0 vs Ensemble vs TTA vs Classifier+YOLO Fusion)
     with 95% Bootstrap Confidence Intervals & Expected Calibration Error (ECE)
  3. Subgroup analysis (Hardware vs. Non-Hardware, Multiscan, and Anatomical Regions)
  4. Quantitative XAI Pointing Game accuracy against ground-truth YOLO boxes

Usage:
    python evaluate_research.py --data_dir "D:\FracAtlas" --weights_dir models --out_dir paper_results
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torchvision import models, transforms as T
from tqdm import tqdm

IMG_SIZE = 320
YOLO_IMGSZ = 960
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EVAL_TF = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------------------
# 1. Leak-Free Patient/Series Clustering via Perceptual Hashing (dHash)
# ----------------------------------------------------------------------------------------
def compute_dhash(img_path: Path, hash_size: int = 8) -> np.ndarray:
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros(hash_size * hash_size, dtype=np.uint8)
    resized = cv2.resize(img, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten().astype(np.uint8)


def build_leak_free_splits(df: pd.DataFrame, hamming_thresh: int = 10, n_splits: int = 5) -> pd.DataFrame:
    hashes = np.vstack([compute_dhash(Path(p)) for p in df["image_path"]])
    n = len(hashes)
    adj = np.zeros((n, n), dtype=np.uint8)

    for i in range(n):
        dists = np.sum(hashes != hashes[i], axis=1)
        adj[i] = (dists <= hamming_thresh).astype(np.uint8)

    _, cluster_ids = connected_components(adj, directed=False)
    df = df.copy()
    df["cluster_id"] = cluster_ids

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["fractured"], df["cluster_id"])):
        df.loc[df.index[val_idx], "fold"] = fold_idx

    return df


# ----------------------------------------------------------------------------------------
# 2. Statistical Metrics, Calibration & Bootstrap 95% CIs
# ----------------------------------------------------------------------------------------
def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_start, b_end in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b_start) & (y_prob < b_end) if b_end < 1.0 else (y_prob >= b_start) & (y_prob <= b_end)
        if np.any(mask):
            acc = np.mean(y_true[mask])
            conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / len(y_true)) * abs(acc - conf)
    return float(ece)


def bootstrap_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.27, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = {"auc": [], "pr_auc": [], "recall": [], "precision": [], "f1": []}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        pred = (yp >= threshold).astype(int)
        stats["auc"].append(roc_auc_score(yt, yp))
        stats["pr_auc"].append(average_precision_score(yt, yp))
        stats["recall"].append(recall_score(yt, pred, zero_division=0))
        stats["precision"].append(precision_score(yt, pred, zero_division=0))
        stats["f1"].append(f1_score(yt, pred, zero_division=0))

    y_pred = (y_prob >= threshold).astype(int)
    summary = {
        "AUC": f"{roc_auc_score(y_true, y_prob):.3f} ({np.percentile(stats['auc'], 2.5):.3f}-{np.percentile(stats['auc'], 97.5):.3f})",
        "PR-AUC": f"{average_precision_score(y_true, y_prob):.3f} ({np.percentile(stats['pr_auc'], 2.5):.3f}-{np.percentile(stats['pr_auc'], 97.5):.3f})",
        "Recall": f"{recall_score(y_true, y_pred, zero_division=0):.3f} ({np.percentile(stats['recall'], 2.5):.3f}-{np.percentile(stats['recall'], 97.5):.3f})",
        "Precision": f"{precision_score(y_true, y_pred, zero_division=0):.3f} ({np.percentile(stats['precision'], 2.5):.3f}-{np.percentile(stats['precision'], 97.5):.3f})",
        "F1": f"{f1_score(y_true, y_pred, zero_division=0):.3f} ({np.percentile(stats['f1'], 2.5):.3f}-{np.percentile(stats['f1'], 97.5):.3f})",
        "Brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ECE": round(expected_calibration_error(y_true, y_prob), 4),
    }
    return summary


# ----------------------------------------------------------------------------------------
# 3. Ground-Truth YOLO Box Loader & Grad-CAM Pointing Game
# ----------------------------------------------------------------------------------------
def load_yolo_gt_boxes(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    if not label_path.exists():
        return np.empty((0, 4))
    boxes = []
    for line in label_path.read_text().strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, xc, yc, w, h = map(float, parts[:5])
        x1 = (xc - w / 2.0) * img_w
        y1 = (yc - h / 2.0) * img_h
        x2 = (xc + w / 2.0) * img_w
        y2 = (yc + h / 2.0) * img_h
        boxes.append([x1, y1, x2, y2])
    return np.array(boxes) if boxes else np.empty((0, 4))


# ----------------------------------------------------------------------------------------
# 4. Main Evaluation Runner
# ----------------------------------------------------------------------------------------
def resolve_image_paths(data_dir: Path) -> pd.DataFrame:
    csv_path = data_dir / "dataset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find {csv_path}")
    df = pd.read_csv(csv_path)

    resolved = []
    for _, row in df.iterrows():
        img_id = str(row["image_id"])
        candidates = [
            data_dir / "images" / "Fractured" / img_id,
            data_dir / "images" / "Non_fractured" / img_id,
            data_dir / "images" / "Non-fractured" / img_id,
            data_dir / "images" / img_id,
        ]
        found = next((str(p) for p in candidates if p.exists()), None)
        resolved.append(found)

    df["image_path"] = resolved
    df = df.dropna(subset=["image_path"]).reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path(r"D:\FracAtlas"))
    parser.add_argument("--weights_dir", type=Path, default=Path("models"))
    parser.add_argument("--out_dir", type=Path, default=Path("paper_results"))
    parser.add_argument("--eval_fold", type=int, default=0, help="Held-out fold index (0-4)")
    parser.add_argument("--threshold", type=float, default=0.27)
    parser.add_argument("--fusion_alpha", type=float, default=0.80)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Indexing FracAtlas metadata & building leak-free grouped splits...")
    df = resolve_image_paths(args.data_dir)
    df = build_leak_free_splits(df, hamming_thresh=10, n_splits=5)
    df.to_csv(args.out_dir / "fracatlas_grouped_5fold_splits.csv", index=False)

    test_df = df[df["fold"] == args.eval_fold].reset_index(drop=True)
    print(f"      Held-out Fold {args.eval_fold}: {len(test_df)} images ({test_df['fractured'].sum()} fractured, {test_df['cluster_id'].nunique()} unique clusters)")

    # Load Models
    print("[2/4] Loading trained backbones & YOLOv8s...")
    nets = {}
    for name in ["resnet50", "efficientnet_b0"]:
        if name == "resnet50":
            net = models.resnet50(weights=None)
            net.fc = nn.Linear(net.fc.in_features, 2)
        else:
            net = models.efficientnet_b0(weights=None)
            net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
        state = torch.load(args.weights_dir / f"{name}_best.pt", map_location=DEVICE, weights_only=True)
        net.load_state_dict(state)
        nets[name] = net.to(DEVICE).eval()

    yolo_path = args.weights_dir / "yolo_best.pt"
    yolo = None
    if yolo_path.exists():
        from ultralytics import YOLO
        yolo = YOLO(str(yolo_path))

    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    cam = GradCAMPlusPlus(model=nets["efficientnet_b0"], target_layers=[nets["efficientnet_b0"].features[-1]])

    # Run Inference on Held-Out Fold
    print("[3/4] Running inference, TTA, score fusion, and Grad-CAM++ Pointing Game...")
    records = []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        img_path = Path(row["image_path"])
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        x_orig = EVAL_TF(img).unsqueeze(0).to(DEVICE)
        x_flip = EVAL_TF(img.transpose(Image.FLIP_LEFT_RIGHT)).unsqueeze(0).to(DEVICE)
        x_batch = torch.cat([x_orig, x_flip], dim=0)

        with torch.no_grad():
            p_res_all = torch.softmax(nets["resnet50"](x_batch).float(), dim=1)[:, 1].cpu().numpy()
            p_eff_all = torch.softmax(nets["efficientnet_b0"](x_batch).float(), dim=1)[:, 1].cpu().numpy()

        p_res, p_res_tta = float(p_res_all[0]), float(p_res_all.mean())
        p_eff, p_eff_tta = float(p_eff_all[0]), float(p_eff_all.mean())
        p_ens = 0.5 * (p_res + p_eff)
        p_ens_tta = 0.5 * (p_res_tta + p_eff_tta)

        max_yolo = 0.0
        if yolo is not None:
            res = yolo.predict(img, imgsz=YOLO_IMGSZ, conf=0.01, max_det=1, verbose=False)[0]
            if len(res.boxes) > 0:
                max_yolo = float(res.boxes.conf[0].item())

        p_fused = args.fusion_alpha * p_ens_tta + (1.0 - args.fusion_alpha) * max_yolo if yolo else p_ens_tta

        pg_hit = np.nan
        if int(row["fractured"]) == 1:
            gt_label_path = args.data_dir / "Annotations" / "YOLO" / f"{img_path.stem}.txt"
            gt_boxes = load_yolo_gt_boxes(gt_label_path, w, h)
            if len(gt_boxes) > 0:
                heat = cam(input_tensor=x_orig, targets=[ClassifierOutputTarget(1)])[0]
                heat_full = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
                py, px = np.unravel_index(np.argmax(heat_full), heat_full.shape)
                pg_hit = int(any(x1 <= px <= x2 and y1 <= py <= y2 for x1, y1, x2, y2 in gt_boxes))

        records.append({
            **row.to_dict(),
            "p_resnet50": p_res,
            "p_efficientnet_b0": p_eff,
            "p_ensemble": p_ens,
            "p_ensemble_tta": p_ens_tta,
            "p_yolo_max": max_yolo,
            "p_fused": p_fused,
            "pointing_game_hit": pg_hit,
        })

    res_df = pd.DataFrame(records)
    res_df.to_csv(args.out_dir / "test_predictions_detailed.csv", index=False)

    # ------------------------------------------------------------------------------------
    # Generate Table 1: Model Ablation & Calibration Summary
    # ------------------------------------------------------------------------------------
    print("[4/4] Computing bootstrap 95% CIs & subgroup tables...")
    y_true = res_df["fractured"].values.astype(int)
    models_to_compare = {
        "ResNet50 (Single)": res_df["p_resnet50"].values,
        "EfficientNet-B0 (Single)": res_df["p_efficientnet_b0"].values,
        "Dual-CNN Ensemble": res_df["p_ensemble"].values,
        "Dual-CNN Ensemble + TTA": res_df["p_ensemble_tta"].values,
        "Multi-Res Fused (Ensemble+TTA+YOLO)": res_df["p_fused"].values,
    }

    ablation_rows = []
    for model_name, probs in models_to_compare.items():
        metrics = bootstrap_metrics(y_true, probs, threshold=args.threshold)
        ablation_rows.append({"Model Variant": model_name, **metrics})

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(args.out_dir / "table1_ablation_metrics.csv", index=False)

    # ------------------------------------------------------------------------------------
    # Generate Table 2: Subgroup & Shortcut Learning Analysis
    # ------------------------------------------------------------------------------------
    subgroups = {
        "All Test Radiographs": res_df,
        "Hardware Present (Implants/Plates)": res_df[res_df["hardware"] == 1],
        "Hardware Absent (Clean Bone)": res_df[res_df["hardware"] == 0],
        "Multi-Scan Views": res_df[res_df["multiscan"] == 1],
        "Single-View Scans": res_df[res_df["multiscan"] == 0],
    }
    for region in ["hand", "leg", "hip", "shoulder"]:
        if region in res_df.columns:
            subgroups[f"Region: {region.capitalize()}"] = res_df[res_df[region] == 1]

    subgroup_rows = []
    for sg_name, sg_df in subgroups.items():
        if len(sg_df) < 5 or sg_df["fractured"].nunique() < 2:
            continue
        yt_sg = sg_df["fractured"].values.astype(int)
        yp_sg = sg_df["p_fused"].values
        pred_sg = (yp_sg >= args.threshold).astype(int)
        fp_rate = float(np.mean(pred_sg[yt_sg == 0] == 1)) if np.any(yt_sg == 0) else np.nan
        pg_acc = float(sg_df["pointing_game_hit"].dropna().mean()) if sg_df["pointing_game_hit"].notna().any() else np.nan

        subgroup_rows.append({
            "Subgroup": sg_name,
            "N (Pos/Neg)": f"{len(sg_df)} ({yt_sg.sum()}/{len(sg_df) - yt_sg.sum()})",
            "ROC-AUC": round(float(roc_auc_score(yt_sg, yp_sg)), 3),
            "PR-AUC": round(float(average_precision_score(yt_sg, yp_sg)), 3),
            "Recall": round(float(recall_score(yt_sg, pred_sg, zero_division=0)), 3),
            "False Positive Rate": round(fp_rate, 3),
            "Grad-CAM++ Pointing Acc": round(pg_acc, 3) if not np.isnan(pg_acc) else "N/A",
        })

    subgroup_df = pd.DataFrame(subgroup_rows)
    subgroup_df.to_csv(args.out_dir / "table2_subgroup_shortcut_analysis.csv", index=False)

    print("\n=== TABLE 1: ABLATION & CALIBRATION ===")
    print(ablation_df.to_string(index=False))
    print("\n=== TABLE 2: SUBGROUP & SHORTCUT ANALYSIS ===")
    print(subgroup_df.to_string(index=False))
    print(f"\nSaved all paper artifacts to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()