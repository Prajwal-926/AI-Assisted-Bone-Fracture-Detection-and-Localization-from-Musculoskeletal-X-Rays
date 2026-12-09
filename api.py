import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models, transforms
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"

EFFNET_WEIGHTS = MODELS_DIR / "efficientnet_b0_best.pt"
RESNET_WEIGHTS = MODELS_DIR / "resnet50_best.pt"
YOLO_WEIGHTS = MODELS_DIR / "yolo_best.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="OsteoVision AI Backend", version="3.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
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


def load_classifier(arch: str, weight_path: Path) -> Tuple[nn.Module, int]:
    if not weight_path.exists():
        raise FileNotFoundError(f"Model weight file not found: {weight_path}")

    try:
        ckpt = torch.load(weight_path, map_location=DEVICE, weights_only=False)
    except TypeError:
        ckpt = torch.load(weight_path, map_location=DEVICE)

    if isinstance(ckpt, nn.Module):
        ckpt.to(DEVICE).eval()
        return ckpt, 2

    state_dict = extract_state_dict(ckpt)
    clean_sd = {clean_key(k): v for k, v in state_dict.items()}

    out_features = 2
    for k, v in clean_sd.items():
        if k.endswith(("fc.weight", "classifier.1.weight", "classifier.weight")) and v.ndim == 2:
            out_features = v.shape[0]
            break

    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, out_features)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_f = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_f, out_features)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    if missing:
        print(f"[OsteoVision][Warning] {arch} missing keys: {missing[:5]}")
    if unexpected:
        print(f"[OsteoVision][Warning] {arch} unexpected keys: {unexpected[:5]}")

    model.to(DEVICE).eval()
    return model, out_features


def prob_from_logits(logits: torch.Tensor, num_classes: int) -> float:
    if num_classes == 1:
        return float(torch.sigmoid(logits.view(-1))[0].item())
    probs = torch.softmax(logits, dim=1)
    return float(probs[0, 1].item())


def apply_clahe_rgb(img_rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def numpy_bgr_to_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG image")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")


def generate_cam_b64(
    extractor, x_tensor: torch.Tensor, num_classes: int, orig_w: int, orig_h: int
) -> str:
    target_idx = 0 if num_classes == 1 else 1
    grayscale_cam = extractor(
        input_tensor=x_tensor,
        targets=[ClassifierOutputTarget(target_idx)],
    )[0]
    cam_resized = cv2.resize(grayscale_cam, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    cam_uint8 = np.uint8(np.clip(cam_resized * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    return numpy_bgr_to_b64(heatmap_bgr)


EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

print(f"[OsteoVision] Loading models on {DEVICE}...")
resnet_model, resnet_classes = load_classifier("resnet50", RESNET_WEIGHTS)
effnet_model, effnet_classes = load_classifier("efficientnet_b0", EFFNET_WEIGHTS)
yolo_model = YOLO(str(YOLO_WEIGHTS))

CAM_EXTRACTORS = {
    "effnet_gradcam++": GradCAMPlusPlus(model=effnet_model, target_layers=[effnet_model.features[-1]]),
    "effnet_gradcam": GradCAM(model=effnet_model, target_layers=[effnet_model.features[-1]]),
    "resnet_gradcam++": GradCAMPlusPlus(model=resnet_model, target_layers=[resnet_model.layer4[-1]]),
    "resnet_gradcam": GradCAM(model=resnet_model, target_layers=[resnet_model.layer4[-1]]),
}
print("[OsteoVision] All models ready.")


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
def health():
    return {
        "status": "online",
        "device": str(DEVICE),
        "models": {
            "resnet50": RESNET_WEIGHTS.exists(),
            "efficientnet_b0": EFFNET_WEIGHTS.exists(),
            "yolov8": YOLO_WEIGHTS.exists(),
        },
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    region: str = Form("Unspecified"),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    pil_orig = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    orig_w, orig_h = pil_orig.size
    img_rgb = np.array(pil_orig)
    clahe_rgb = apply_clahe_rgb(img_rgb)
    pil_clahe = Image.fromarray(clahe_rgb)

    x_orig = EVAL_TRANSFORM(pil_clahe).unsqueeze(0).to(DEVICE)
    x_flip = EVAL_TRANSFORM(pil_clahe.transpose(Image.FLIP_LEFT_RIGHT)).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        p_resnet = 0.5 * (
            prob_from_logits(resnet_model(x_orig), resnet_classes)
            + prob_from_logits(resnet_model(x_flip), resnet_classes)
        )
        p_effnet = 0.5 * (
            prob_from_logits(effnet_model(x_orig), effnet_classes)
            + prob_from_logits(effnet_model(x_flip), effnet_classes)
        )

    p_ensemble_tta = 0.45 * p_resnet + 0.55 * p_effnet

    heatmaps = {
        "effnet_gradcam++": generate_cam_b64(CAM_EXTRACTORS["effnet_gradcam++"], x_orig, effnet_classes, orig_w, orig_h),
        "effnet_gradcam": generate_cam_b64(CAM_EXTRACTORS["effnet_gradcam"], x_orig, effnet_classes, orig_w, orig_h),
        "resnet_gradcam++": generate_cam_b64(CAM_EXTRACTORS["resnet_gradcam++"], x_orig, resnet_classes, orig_w, orig_h),
        "resnet_gradcam": generate_cam_b64(CAM_EXTRACTORS["resnet_gradcam"], x_orig, resnet_classes, orig_w, orig_h),
    }

    yolo_results = yolo_model.predict(source=img_rgb, conf=0.25, verbose=False)[0]
    boxes: List[Dict[str, Any]] = []
    max_yolo_conf = 0.0

    if yolo_results.boxes is not None and len(yolo_results.boxes) > 0:
        for box in yolo_results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            label = yolo_results.names.get(cls_id, "Fracture").capitalize()
            max_yolo_conf = max(max_yolo_conf, conf)
            boxes.append({
                "x": round(x1 / orig_w, 5),
                "y": round(y1 / orig_h, 5),
                "w": round((x2 - x1) / orig_w, 5),
                "h": round((y2 - y1) / orig_h, 5),
                "conf": round(conf, 4),
                "label": label,
            })

    if max_yolo_conf > 0:
        fused_score = 0.65 * p_ensemble_tta + 0.35 * max_yolo_conf
    else:
        fused_score = 0.85 * p_ensemble_tta

    raw_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    return {
        "filename": file.filename or "Uploaded_XRay.png",
        "region": region,
        "width": orig_w,
        "height": orig_h,
        "resolution": f"{orig_w} × {orig_h} px",
        "fracture_detected": bool(fused_score >= 0.50),
        "raw_image_b64": numpy_bgr_to_b64(raw_bgr),
        "heatmaps": heatmaps,
        "boxes": boxes,
        "scores": {
            "resnet": round(p_resnet, 4),
            "effnet": round(p_effnet, 4),
            "tta": round(p_ensemble_tta, 4),
            "yolo": round(max_yolo_conf, 4),
            "fused": round(fused_score, 4),
        },
    }