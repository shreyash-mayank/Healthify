"""
HealthAI — X-Ray Prediction Engine v2 (Fixed)
==============================================
Fixes the uniform 19% prediction problem by:
  1. CLAHE preprocessing (same as training)
  2. X-ray specific normalization (not ImageNet values)
  3. EfficientNet-B3 architecture match
  4. Proper checkpoint loading (saved as dict, not raw state_dict)

Usage:
  from xray_predict_v2 import predict_xray, xray_status
"""

import os, json, base64, re, io, cv2, warnings
import numpy as np
from PIL import Image
warnings.filterwarnings("ignore")

BASE       = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR   = os.path.join(BASE, "checkpoints")
MODEL_PATH = os.path.join(CKPT_DIR, "xray_efficientnet_b3.pth")
META_PATH  = os.path.join(CKPT_DIR, "xray_metadata_v2.json")

_model = _tfm = _meta = _device = _mode = None

# ── Clinical content ──────────────────────────────────────────────────────────
FINDINGS = {
    "pneumonia"    : "Increased opacity with consolidation pattern in one or both lung fields. Findings suggest alveolar infiltrates consistent with active pulmonary infection.",
    "copd"         : "Hyperinflated lung fields with flattened hemidiaphragms and increased AP diameter. Features consistent with obstructive airway disease or emphysema.",
    "tuberculosis" : "Fibrotic or infiltrative changes with predominantly upper lobe distribution. Pattern raises concern for tuberculosis — active or healed sequelae.",
    "lung_lesion"  : "Focal nodular opacity or mass lesion identified in the lung parenchyma. Requires urgent characterisation with CT chest.",
    "pneumothorax" : "Visible pleural line with absence of lung markings peripherally. Consistent with pneumothorax — may require urgent intervention.",
    "cardiomegaly" : "Cardiothoracic ratio appears increased beyond 0.5. Consistent with cardiomegaly requiring cardiac evaluation.",
    "other"        : "Chest radiograph shows non-specific findings requiring clinical correlation. No single definitive pathological pattern identified.",
    "normal"       : "Lung fields appear clear bilaterally. Normal cardiac silhouette. No acute consolidation, effusion, or pneumothorax identified.",
}

RECOMMENDATIONS = {
    "pneumonia"    : "1. See a doctor immediately — do not delay.\n2. Blood tests: CBC, CRP, blood culture if severe.\n3. Monitor oxygen saturation.\n4. Do not self-medicate with antibiotics.",
    "copd"         : "1. Consult a pulmonologist for formal evaluation.\n2. Spirometry (PFT) to confirm and grade severity.\n3. Smoking cessation is the single most important step.\n4. Bronchodilator therapy assessment.",
    "tuberculosis" : "1. URGENT: Visit DOTS centre or government TB clinic today.\n2. Sputum AFB smear + CBNAAT/GeneXpert test required.\n3. TB is fully curable — do not delay.\n4. All household contacts must be screened.",
    "lung_lesion"  : "1. CT chest scan urgently recommended.\n2. Do not ignore — early detection is critical.\n3. Consult a pulmonologist or oncologist.\n4. Biopsy may be required for diagnosis.",
    "pneumothorax" : "1. EMERGENCY — go to hospital immediately.\n2. May require chest tube or needle aspiration.\n3. Do not delay — condition can worsen rapidly.",
    "cardiomegaly" : "1. Consult a cardiologist for cardiac evaluation.\n2. ECG and echocardiogram recommended.\n3. Blood pressure and heart failure assessment needed.",
    "other"        : "1. Consult a radiologist for detailed review.\n2. CT chest may be recommended.\n3. Clinical correlation with symptoms essential.",
    "normal"       : "1. X-ray appears normal — reassuring.\n2. Monitor symptoms if they continue.\n3. See a doctor if breathing difficulty persists.",
}


def apply_clahe(img_array: np.ndarray) -> np.ndarray:
    """Apply CLAHE — must match training preprocessing exactly."""
    if img_array.ndim == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def _load():
    global _model, _tfm, _meta, _device, _mode
    if _mode is not None:
        return

    # ── Try local EfficientNet-B3 ─────────────────────────────────────────────
    try:
        import torch
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        import torchvision.models as models
        import torch.nn as nn

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Model weights not found — run xray_train_v2.py")
        if not os.path.exists(META_PATH):
            raise FileNotFoundError("Metadata not found")

        with open(META_PATH) as f:
            _meta = json.load(f)

        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        size    = _meta.get("img_size", 300)
        mean    = _meta.get("normalize_mean", [0.5056, 0.5056, 0.5056])
        std     = _meta.get("normalize_std",  [0.2522, 0.2522, 0.2522])

        # Rebuild EfficientNet-B3 architecture
        net = models.efficientnet_b3(weights=None)
        in_features = net.classifier[1].in_features
        net.classifier = nn.Sequential(
            nn.Dropout(0.4, inplace=True),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, _meta["num_classes"]),
        )

        # Load checkpoint (saved as dict)
        ckpt = torch.load(MODEL_PATH, map_location=_device)
        if isinstance(ckpt, dict) and "model_state" in ckpt:
            net.load_state_dict(ckpt["model_state"])
        else:
            net.load_state_dict(ckpt)  # backward compat

        net.eval().to(_device)
        _model = net

        # Build inference transform — MUST match val_transform in training
        _tfm = A.Compose([
            A.Resize(size, size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
        _mode = "local"
        print(f"[XRay v2] ✅ EfficientNet-B3 loaded on {_device}")
        print(f"[XRay v2]    Accuracy: {_meta.get('test_accuracy',0)*100:.1f}%")

    except Exception as e:
        print(f"[XRay v2] Local model unavailable: {e}")
        if os.environ.get("ANTHROPIC_API_KEY"):
            _mode = "claude_api"
            print("[XRay v2] ✅ Claude Vision API fallback active")
        else:
            _mode = "offline"
            print("[XRay v2] ⚠️  No model and no API key — offline")


def _predict_local(image_bytes: bytes) -> dict:
    import torch

    # Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = np.array(Image.open(io.BytesIO(image_bytes)).convert("L"))

    # Apply CLAHE — same as training
    img_rgb = apply_clahe(img)

    # Transform
    aug    = _tfm(image=img_rgb)
    tensor = aug["image"].unsqueeze(0).to(_device)

    import torch
    with torch.no_grad():
        probs = torch.softmax(_model(tensor), dim=1)[0].cpu().numpy()

    classes = _meta["classes"]
    disp    = _meta["display_names"]
    top_idx = np.argsort(probs)[::-1]

    top3 = [{"disease": classes[i],
              "display": disp.get(classes[i], classes[i]),
              "confidence": round(float(probs[i]), 4)}
             for i in top_idx[:3]]

    best     = top3[0]
    conf_lvl = "high"   if best["confidence"] >= 0.70 else \
               "medium" if best["confidence"] >= 0.45 else "low"

    return {
        "source"          : "local_efficientnet_b3",
        "image_type"      : "Chest X-Ray",
        "likely_disease"  : best["disease"],
        "disease_display" : best["display"],
        "category"        : "respiratory",
        "confidence_score": best["confidence"],
        "confidence_level": conf_lvl,
        "top3"            : top3,
        "findings"        : FINDINGS.get(best["disease"], ""),
        "recommendations" : RECOMMENDATIONS.get(best["disease"], ""),
        "disclaimer"      : "AI screening only. Always consult a qualified doctor.",
    }


def _predict_claude(image_bytes: bytes, media_type: str,
                    symptoms: str = "", lab: str = "") -> dict:
    import anthropic
    client  = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    context = (f"Patient symptoms: {symptoms}\n" if symptoms else "") + \
              (f"Lab results: {lab}\n" if lab else "")
    prompt  = f"""{context}
You are an expert radiologist AI. Analyse this chest X-ray.
Reply ONLY with valid JSON (no markdown fences):
{{
  "image_type": "Chest X-Ray",
  "findings": "2-3 sentences describing radiological findings",
  "likely_disease": "pneumonia|copd|tuberculosis|lung_lesion|pneumothorax|cardiomegaly|other|normal",
  "disease_display": "full readable name",
  "category": "respiratory",
  "confidence_level": "high|medium|low",
  "confidence_score": 0.0,
  "top3": [
    {{"disease":"...","display":"...","confidence":0.0}},
    {{"disease":"...","display":"...","confidence":0.0}},
    {{"disease":"...","display":"...","confidence":0.0}}
  ],
  "recommendations": "numbered steps",
  "disclaimer": "AI screening only. Always consult a qualified doctor."
}}"""
    b64  = base64.standard_b64encode(image_bytes).decode()
    resp = client.messages.create(
        model="claude-opus-4-5", max_tokens=1024,
        messages=[{"role": "user", "content": [
            {"type": "image",
             "source": {"type": "base64", "media_type": media_type, "data": b64}},
            {"type": "text", "text": prompt}
        ]}])
    raw   = resp.content[0].text
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if not match:
        raise ValueError("Could not parse Claude response")
    result           = json.loads(match.group())
    result["source"] = "claude_vision_api"
    return result


def predict_xray(image_bytes: bytes,
                 media_type: str = "image/png",
                 symptoms:   str = "",
                 lab:        str = "") -> dict:
    _load()
    try:
        if _mode == "local":
            return _predict_local(image_bytes)
        elif _mode == "claude_api":
            return _predict_claude(image_bytes, media_type, symptoms, lab)
        else:
            return {
                "error"          : "Image analysis offline. Train model first: python xray_train_v2.py",
                "source"         : "offline",
                "likely_disease" : "unknown",
                "disease_display": "Analysis Unavailable",
                "category"       : "unknown",
                "confidence_score": 0.0,
                "confidence_level": "low",
                "top3"           : [],
                "findings"       : "Cannot be processed right now.",
                "recommendations": "Run: python xray_train_v2.py",
                "disclaimer"     : "AI screening only. Always consult a qualified doctor.",
            }
    except Exception as e:
        return {
            "error": str(e), "source": "error",
            "likely_disease": "unknown", "disease_display": "Analysis Failed",
            "category": "unknown", "confidence_score": 0.0,
            "confidence_level": "low", "top3": [],
            "findings": f"Error: {str(e)}", "recommendations": "Try again.",
            "disclaimer": "AI screening only. Always consult a qualified doctor.",
        }


def xray_status() -> dict:
    _load()
    return {
        "status"  : "online" if _mode in ["local", "claude_api"] else "offline",
        "mode"    : _mode,
        "version" : "v2",
        "classes" : _meta["classes"] if _meta else None,
        "accuracy": _meta.get("test_accuracy") if _meta else None,
    }


if __name__ == "__main__":
    import sys, glob
    s = xray_status()
    print(f"\n=== X-Ray Predictor v2 ===")
    print(f"Mode    : {s['mode']}")
    print(f"Status  : {s['status']}")
    print(f"Classes : {s['classes']}")
    print(f"Acc     : {s['accuracy']}")
    for path in (sys.argv[1:] or glob.glob("*.png")[:2]):
        with open(path, "rb") as f:
            r = predict_xray(f.read())
        print(f"\n{path}:")
        print(f"  Disease : {r.get('disease_display')}")
        print(f"  Conf    : {r.get('confidence_score',0)*100:.1f}% ({r.get('confidence_level')})")
        top3_str = [(t['display'], str(round(t['confidence']*100))+'%') for t in r.get('top3',[])]
        print(f"  Top3    : {top3_str}")
