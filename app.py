"""
AI-Assisted Musculoskeletal Fracture Screening & Localization System
(Research Prototype — Multi-Resolution Cascade with TTA, Score Fusion & Quantitative XAI)

Run:
    streamlit run app.py
"""
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T

st.set_page_config(
    page_title="FracScreen-XAI | Research Prototype",
    page_icon="🦴",
    layout="wide",
)

# ----------------------------------------------------------------------------------------
# Constants & Preprocessing (Compatible with existing 320px & 960px trained weights)
# ----------------------------------------------------------------------------------------
IMG_SIZE = 320
YOLO_IMGSZ = 960
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EVAL_TF = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------------------
# Image Enhancement & Geometric Utilities
# ----------------------------------------------------------------------------------------
def apply_clahe_rgb(img: Image.Image, clip_limit: float = 2.5) -> np.ndarray:
    """Enhances cortical bone boundaries using CLAHE on luminance channel."""
    arr = np.array(img.convert("RGB"))
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2RGB)
    return enhanced


def compute_pointing_game(heatmap_320: np.ndarray, boxes_xyxy: np.ndarray, orig_w: int, orig_h: int):
    """
    Quantitative XAI metric: checks if the peak Grad-CAM activation lands inside any
    predicted fracture box and computes the fraction of saliency energy inside boxes.
    """
    if len(boxes_xyxy) == 0:
        return None, 0.0

    heat_resized = cv2.resize(heatmap_320, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    peak_y, peak_x = np.unravel_index(np.argmax(heat_resized), heat_resized.shape)

    box_mask = np.zeros((orig_h, orig_w), dtype=bool)
    hit = False
    for x1, y1, x2, y2 in boxes_xyxy:
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(orig_w, int(x2)), min(orig_h, int(y2))
        box_mask[iy1:iy2, ix1:ix2] = True
        if ix1 <= peak_x <= ix2 and iy1 <= peak_y <= iy2:
            hit = True

    total_energy = float(np.sum(heat_resized)) + 1e-8
    energy_in_box = float(np.sum(heat_resized[box_mask])) / total_energy
    return hit, energy_in_box


# ----------------------------------------------------------------------------------------
# Model Loading (Cached)
# ----------------------------------------------------------------------------------------
def extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model", "net"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
        return ckpt
    raise ValueError("Unsupported checkpoint format")


def clean_key(key: str) -> str:
    for prefix in ("module.", "model.", "backbone."):
        if key.startswith(prefix):
            key = key[len(prefix):]
    return key


def build_classifier(name: str, out_features: int = 2) -> nn.Module:
    if name == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, out_features)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, out_features)
    else:
        raise ValueError(f"Unsupported architecture: {name}")
    return m


@st.cache_resource(show_spinner="Loading classification backbones...")
def load_classifiers(folder: str):
    nets = {}
    for name in ["resnet50", "efficientnet_b0"]:
        path = Path(folder) / f"{name}_best.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing weights file: {path}")

        try:
            ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location=DEVICE)

        if isinstance(ckpt, nn.Module):
            nets[name] = ckpt.to(DEVICE).eval()
            continue

        raw_sd = extract_state_dict(ckpt)
        state = {clean_key(k): v for k, v in raw_sd.items()}

        net = build_classifier(name, out_features=2)
        net.load_state_dict(state, strict=False)
        nets[name] = net.to(DEVICE).eval()
    return nets


@st.cache_resource(show_spinner="Loading YOLOv8s localizer...")
def load_yolo(folder: str):
    path = Path(folder) / "yolo_best.pt"
    if not path.exists():
        return None
    from ultralytics import YOLO
    return YOLO(str(path))


# ----------------------------------------------------------------------------------------
# Inference: Classifier (with TTA), Grad-CAM, and Multi-Resolution Score Fusion
# ----------------------------------------------------------------------------------------
def predict_classifier(nets, img: Image.Image, use_tta: bool = True):
    x_orig = EVAL_TF(img).unsqueeze(0).to(DEVICE)
    views = [x_orig]
    if use_tta:
        img_flip = img.transpose(Image.FLIP_LEFT_RIGHT)
        views.append(EVAL_TF(img_flip).unsqueeze(0).to(DEVICE))

    batch = torch.cat(views, dim=0)
    probs = {}
    with torch.no_grad():
        for name, net in nets.items():
            view_probs = torch.softmax(net(batch).float(), dim=1)[:, 1]
            probs[name] = float(view_probs.mean().item())

    probs["cls_ensemble"] = 0.5 * (probs["resnet50"] + probs["efficientnet_b0"])
    return x_orig, probs


def compute_gradcam(net, name: str, x: torch.Tensor, img: Image.Image, method: str = "GradCAM"):
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    layer = net.features[-1] if name == "efficientnet_b0" else net.layer4[-1]
    cam_cls = GradCAMPlusPlus if method == "GradCAM++" else GradCAM
    with cam_cls(model=net, target_layers=[layer]) as cam:
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0]

    rgb = np.asarray(img.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    return heat, overlay


def draw_detections(img: Image.Image, boxes_xyxy, confs, color=(255, 45, 45)):
    arr = np.array(img).copy()
    thick = max(2, int(round(min(arr.shape[:2]) / 250)))
    for (x1, y1, x2, y2), c in zip(boxes_xyxy, confs):
        cv2.rectangle(arr, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
        label = f"Fracture {c:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, max(0.55, thick / 3), max(1, thick - 1))
        y_text = max(th + 8, int(y1) - 4)
        cv2.rectangle(arr, (int(x1), y_text - th - 6), (int(x1) + tw + 6, y_text + 2), color, -1)
        cv2.putText(
            arr,
            label,
            (int(x1) + 3, y_text - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.55, thick / 3),
            (255, 255, 255),
            max(1, thick - 1),
        )
    return arr


def show_image(image, caption=None):
    try:
        st.image(image, caption=caption, width="stretch")
    except Exception:
        st.image(image, caption=caption, use_column_width=True)


# ----------------------------------------------------------------------------------------
# Sidebar Configuration
# ----------------------------------------------------------------------------------------
st.sidebar.header("Pipeline & Research Settings")
weights_dir = Path(st.sidebar.text_input("Weights directory", "models"))

use_tta = st.sidebar.checkbox(
    "Enable Test-Time Augmentation (TTA)",
    value=True,
    help="Averages predictions across original and horizontally flipped radiographs.",
)

use_fusion = st.sidebar.checkbox(
    "Enable Multi-Resolution Score Fusion",
    value=True,
    help="Fuses 320px global classifier probability with 960px YOLO peak confidence.",
)

fusion_alpha = st.sidebar.slider(
    "Classifier weight (α) in fusion",
    0.50, 1.00, 0.80, 0.05,
    disabled=not use_fusion,
    help="P_final = α * P_classifier + (1 - α) * max(P_YOLO). Helps rescue small hairline fractures.",
)

ens_threshold = st.sidebar.slider(
    "Screening decision threshold",
    0.05, 0.95, 0.27, 0.01,
    help="Validation-tuned sensitivity operating point (~85% target recall).",
)

yolo_conf = st.sidebar.slider(
    "Localization threshold (YOLO conf)",
    0.01, 0.90, 0.21, 0.01,
)

cam_choice = st.sidebar.selectbox("XAI Backbone", ["efficientnet_b0", "resnet50"])
cam_method = st.sidebar.selectbox("XAI Attribution Method", ["GradCAM++", "GradCAM"])
show_regions_when_negative = st.sidebar.checkbox(
    "Force localization on negative screens", value=False
)

# ----------------------------------------------------------------------------------------
# Main Application Layout
# ----------------------------------------------------------------------------------------
st.title("🦴 Multi-Resolution Bone Fracture Screening & XAI System")
st.warning(
    "**Academic Research Prototype — Not Cleared for Clinical Diagnosis.** "
    "Built on FracAtlas (320px Dual-CNN Screening + 960px YOLOv8s Localization). "
    "Orthopedic hardware (plates, screws, casts) may trigger shortcut activations."
)

try:
    nets = load_classifiers(str(weights_dir))
except FileNotFoundError as e:
    st.error(str(e))
    st.info("Place `resnet50_best.pt` and `efficientnet_b0_best.pt` inside the weights folder.")
    st.stop()

yolo = load_yolo(str(weights_dir))
if yolo is None:
    st.info("`yolo_best.pt` not found; spatial localization and late fusion are disabled.")

upload = st.file_uploader("Upload musculoskeletal radiograph (JPG/PNG)", type=["jpg", "jpeg", "png"])
if upload is None:
    st.caption("Tip: Evaluate on leak-free grouped test splits generated by `evaluate_research.py`.")
    st.stop()

img = Image.open(upload).convert("RGB")
orig_w, orig_h = img.size

# 1. Global Classifier Inference
x_tensor, probs = predict_classifier(nets, img, use_tta=use_tta)

# 2. High-Resolution YOLO Inference
boxes, confs, fallback = np.empty((0, 4)), np.empty((0,)), False
max_yolo_conf = 0.0
if yolo is not None:
    res = yolo.predict(img, imgsz=YOLO_IMGSZ, conf=yolo_conf, verbose=False)[0]
    if len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        max_yolo_conf = float(np.max(confs))
    else:
        res_fb = yolo.predict(img, imgsz=YOLO_IMGSZ, conf=0.01, max_det=1, verbose=False)[0]
        if len(res_fb.boxes) > 0:
            boxes = res_fb.boxes.xyxy.cpu().numpy()
            confs = res_fb.boxes.conf.cpu().numpy()
            max_yolo_conf = float(np.max(confs))
            fallback = True

# 3. Late Score Fusion
if use_fusion and yolo is not None:
    final_prob = fusion_alpha * probs["cls_ensemble"] + (1.0 - fusion_alpha) * max_yolo_conf
else:
    final_prob = probs["cls_ensemble"]

positive = final_prob >= ens_threshold

# 4. Compute XAI Attribution & Spatial Agreement
heat_320, gradcam_img = compute_gradcam(nets[cam_choice], cam_choice, x_tensor, img, method=cam_method)
active_boxes = boxes if (positive or show_regions_when_negative) else np.empty((0, 4))
pg_hit, energy_ratio = compute_pointing_game(heat_320, active_boxes, orig_w, orig_h)

# ----------------------------------------------------------------------------------------
# 4-Column Research Visualization Grid
# ----------------------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.subheader("1. Raw Radiograph")
    show_image(img, caption=f"{upload.name} ({orig_w}×{orig_h} px)")

with c2:
    st.subheader("2. CLAHE Cortex View")
    clahe_vis = apply_clahe_rgb(img)
    show_image(clahe_vis, caption="Contrast-enhanced cortical boundaries (L-channel CLAHE)")

with c3:
    st.subheader("3. Screening & XAI")
    if positive:
        st.error(f"**Positive Screen** (P = {final_prob:.3f})")
    else:
        st.success(f"**Negative Screen** (P = {final_prob:.3f})")

    st.progress(min(max(final_prob, 0.0), 1.0))
    st.caption(
        f"ResNet50: `{probs['resnet50']:.3f}` | EfficientNet-B0: `{probs['efficientnet_b0']:.3f}`  \n"
        f"320px Ensemble: `{probs['cls_ensemble']:.3f}` | YOLO Max: `{max_yolo_conf:.3f}`"
    )
    show_image(gradcam_img, caption=f"{cam_method} ({cam_choice}) saliency map")

with c4:
    st.subheader("4. Localization")
    if yolo is None:
        st.write("YOLO weights not loaded.")
    elif not positive and not show_regions_when_negative:
        st.info("Localization suppressed on negative screen. Toggle sidebar option to inspect.")
    elif len(confs) == 0:
        st.warning("No candidate region detected even at conf = 0.01.")
    elif fallback:
        show_image(
            draw_detections(img, boxes, confs, color=(240, 150, 0)),
            caption=f"Low-confidence fallback region ({confs[0]:.2f} < {yolo_conf:.2f})",
        )
    else:
        show_image(
            draw_detections(img, boxes, confs, color=(235, 45, 45)),
            caption=f"{len(confs)} region(s) detected at conf ≥ {yolo_conf:.2f}",
        )

    if pg_hit is not None:
        st.metric(
            "XAI–Detector Spatial Agreement",
            "HIT ✓" if pg_hit else "MISS ✗",
            delta=f"{energy_ratio * 100:.1f}% saliency energy inside box",
        )

# ----------------------------------------------------------------------------------------
# Case Logging for Paper Failure-Mode & Subgroup Qualitative Tables
# ----------------------------------------------------------------------------------------
with st.expander("Log Case Study for Research Paper Appendix"):
    col_m1, col_m2, col_m3 = st.columns(3)
    anatomy = col_m1.selectbox("Anatomical Region", ["Unknown", "Hand/Wrist", "Leg/Ankle", "Hip/Pelvis", "Shoulder/Clavicle"])
    has_hardware = col_m2.checkbox("Contains Orthopedic Hardware / Cast?")
    ground_truth = col_m3.selectbox("Ground Truth Label", ["Unverified", "Fractured (TP/FN)", "Normal (TN/FP)"])
    notes = st.text_input("Failure-mode / radiologist observation notes", "")

    case_record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "filename": upload.name,
        "resolution": f"{orig_w}x{orig_h}",
        "anatomy": anatomy,
        "hardware_or_cast": has_hardware,
        "ground_truth": ground_truth,
        "tta_enabled": use_tta,
        "fusion_enabled": use_fusion,
        "resnet50_prob": round(probs["resnet50"], 4),
        "efficientnet_b0_prob": round(probs["efficientnet_b0"], 4),
        "ensemble_prob": round(probs["cls_ensemble"], 4),
        "yolo_max_conf": round(max_yolo_conf, 4),
        "final_fused_prob": round(final_prob, 4),
        "threshold": ens_threshold,
        "predicted_positive": positive,
        "pointing_game_hit": pg_hit,
        "saliency_energy_in_box": round(energy_ratio, 4),
        "notes": notes,
    }
    st.download_button(
        "Download Case JSON Record",
        data=json.dumps(case_record, indent=2),
        file_name=f"case_{Path(upload.name).stem}.json",
        mime="application/json",
    )