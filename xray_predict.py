"""
HealthAI — X-Ray Prediction Engine
=====================================
Auto-selects best available mode:
  1. Local DenseNet-121  (after running xray_train.py)
  2. Claude Vision API   (fallback if model not trained — needs ANTHROPIC_API_KEY)
  3. Offline error       (graceful message if neither available)

Usage:
  from xray_predict import predict_xray, xray_status
  result = predict_xray(image_bytes, media_type="image/png")
"""

import os, json, base64, re, io, warnings
import numpy as np
from PIL import Image
warnings.filterwarnings("ignore")

BASE       = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR   = os.path.join(BASE, "checkpoints")
MODEL_PATH = os.path.join(CKPT_DIR, "xray_densenet121.pth")
META_PATH  = os.path.join(CKPT_DIR, "xray_metadata.json")

# ── Singleton state ───────────────────────────────────────────────────────────
_model = _tfm = _meta = _device = _mode = None

# ── Clinical content for each disease ─────────────────────────────────────────
FINDINGS = {
    "pneumonia":
        "Increased opacity with consolidation pattern in lung field(s). "
        "Findings consistent with alveolar infiltrates suggesting active pulmonary infection.",
    "copd":
        "Hyperinflated lung fields with increased AP diameter and flattened hemidiaphragms. "
        "Features consistent with obstructive airway disease / emphysema.",
    "tuberculosis":
        "Fibrotic or infiltrative changes noted, predominantly upper lobe distribution. "
        "Pattern raises concern for tuberculosis — active or healed sequelae.",
    "lung_lesion":
        "Focal opacity or nodular density identified in the lung field. "
        "Requires further characterisation with CT chest and clinical correlation.",
    "pneumothorax":
        "Pleural line visible with absence of lung markings peripheral to it. "
        "Findings consistent with pneumothorax.",
    "cardiomegaly":
        "Cardiothoracic ratio appears increased (>0.5). "
        "Findings consistent with cardiomegaly. Cardiac evaluation recommended.",
    "other":
        "Chest radiograph shows findings requiring clinical correlation. "
        "No single definitive disease pattern identified.",
    "normal":
        "Lung fields clear bilaterally. Normal cardiac silhouette. "
        "No acute consolidation, effusion, or pneumothorax identified.",
}

RECOMMENDATIONS = {
    "pneumonia":
        "1. See a doctor immediately — do not delay.\n"
        "2. Blood tests needed: CBC, CRP, sputum culture.\n"
        "3. Check oxygen saturation with pulse oximetry.\n"
        "4. Do not self-medicate with antibiotics.",
    "copd":
        "1. Consult a pulmonologist for formal evaluation.\n"
        "2. Spirometry (PFT) test to confirm and grade severity.\n"
        "3. Smoking cessation is the single most important step.\n"
        "4. Bronchodilator therapy assessment needed.",
    "tuberculosis":
        "1. URGENT: Visit a DOTS centre or government TB clinic today.\n"
        "2. Sputum AFB smear + CBNAAT/GeneXpert test required.\n"
        "3. TB is fully curable — do not delay starting treatment.\n"
        "4. All household contacts must be screened.",
    "lung_lesion":
        "1. CT chest scan urgently recommended — do not ignore.\n"
        "2. Early detection is critical for good outcomes.\n"
        "3. Consult a pulmonologist or oncologist.\n"
        "4. Biopsy may be required to confirm diagnosis.",
    "pneumothorax":
        "1. EMERGENCY — go to hospital immediately.\n"
        "2. May require chest tube or needle aspiration.\n"
        "3. Do not delay — condition can worsen rapidly.",
    "cardiomegaly":
        "1. Consult a cardiologist for full cardiac evaluation.\n"
        "2. ECG and echocardiogram are recommended.\n"
        "3. Blood pressure and heart failure assessment needed.",
    "other":
        "1. Consult a radiologist for detailed review.\n"
        "2. CT chest may be recommended for further workup.\n"
        "3. Clinical correlation with your symptoms is essential.",
    "normal":
        "1. X-ray appears normal — reassuring.\n"
        "2. Continue monitoring symptoms if they persist.\n"
        "3. Consult a doctor if breathing difficulty continues.",
}


def _load():
    """Load model once, cache in module-level variables."""
    global _model, _tfm, _meta, _device, _mode
    if _mode is not None:
        return

    # ── Try local PyTorch DenseNet-121 ────────────────────────────────────────
    try:
        import torch
        import torchvision.transforms as T
        import torchvision.models as models
        import torch.nn as nn

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Model weights not found")
        if not os.path.exists(META_PATH):
            raise FileNotFoundError("Metadata not found")

        with open(META_PATH) as f:
            _meta = json.load(f)

        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        size    = _meta.get("img_size", 224)

        net = models.densenet121(weights=None)
        net.classifier = nn.Sequential(
            nn.Linear(net.classifier.in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, _meta["num_classes"]),
        )
        net.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
        net.eval().to(_device)
        _model = net

        _tfm = T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(_meta["normalize_mean"], _meta["normalize_std"]),
        ])
        _mode = "local"
        print(f"[XRay] ✅ DenseNet-121 loaded — {_meta['num_classes']} classes on {_device}")

    except Exception as e:
        print(f"[XRay] Local model unavailable: {e}")
        if os.environ.get("ANTHROPIC_API_KEY"):
            _mode = "claude_api"
            print("[XRay] ✅ Claude Vision API fallback active")
        else:
            _mode = "offline"
            print("[XRay] ⚠️  No model and no API key — image analysis offline")


def _predict_local(image_bytes: bytes) -> dict:
    """Run inference using local DenseNet-121."""
    import torch

    img    = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = _tfm(img).unsqueeze(0).to(_device)

    with torch.no_grad():
        probs = torch.softmax(_model(tensor), dim=1)[0].cpu().numpy()

    classes  = _meta["classes"]
    disp     = _meta["display_names"]
    top_idx  = np.argsort(probs)[::-1]

    top3 = [
        {"disease":   classes[i],
         "display":   disp.get(classes[i], classes[i]),
         "confidence": round(float(probs[i]), 4)}
        for i in top_idx[:3]
    ]
    best     = top3[0]
    conf_lvl = "high"   if best["confidence"] >= 0.70 else \
               "medium" if best["confidence"] >= 0.45 else "low"

    return {
        "source"          : "local_densenet121",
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
    """Fallback: use Claude Vision API for image analysis."""
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    context = ""
    if symptoms: context += f"Patient symptoms: {symptoms}\n"
    if lab:      context += f"Lab results: {lab}\n"

    prompt = f"""{context}
You are an expert radiologist AI. Analyse this chest X-ray carefully.
Reply ONLY with this exact JSON — no markdown, no explanation outside JSON:
{{
  "image_type": "Chest X-Ray",
  "findings": "2-3 sentence radiological description of key findings",
  "likely_disease": "one of: pneumonia|copd|tuberculosis|lung_lesion|pneumothorax|cardiomegaly|other|normal",
  "disease_display": "full readable disease name",
  "category": "respiratory",
  "confidence_level": "high|medium|low",
  "confidence_score": 0.0,
  "top3": [
    {{"disease": "...", "display": "...", "confidence": 0.0}},
    {{"disease": "...", "display": "...", "confidence": 0.0}},
    {{"disease": "...", "display": "...", "confidence": 0.0}}
  ],
  "recommendations": "numbered action steps, each on new line",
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


# ── PUBLIC API ────────────────────────────────────────────────────────────────
def predict_xray(image_bytes: bytes,
                 media_type:  str = "image/png",
                 symptoms:    str = "",
                 lab:         str = "") -> dict:
    """
    Predict disease from chest X-ray.

    Args:
        image_bytes : raw bytes of uploaded image
        media_type  : "image/png" | "image/jpeg" | "image/webp"
        symptoms    : optional symptom text for context
        lab         : optional lab results text for context

    Returns dict with keys:
        source, image_type, likely_disease, disease_display, category,
        confidence_score, confidence_level, top3, findings,
        recommendations, disclaimer
    """
    _load()
    try:
        if _mode == "local":
            return _predict_local(image_bytes)
        elif _mode == "claude_api":
            return _predict_claude(image_bytes, media_type, symptoms, lab)
        else:
            return {
                "error"          : "Cannot be processed right now.",
                "source"         : "offline",
                "likely_disease" : "unknown",
                "disease_display": "Analysis Unavailable",
                "category"       : "unknown",
                "confidence_score": 0.0,
                "confidence_level": "low",
                "top3"           : [],
                "findings"       : "Model not loaded. Run xray_train.py to train.",
                "recommendations": "Please try again later.",
                "disclaimer"     : "AI screening only. Always consult a qualified doctor.",
            }
    except Exception as e:
        return {
            "error"          : str(e),
            "source"         : "error",
            "likely_disease" : "unknown",
            "disease_display": "Analysis Failed",
            "category"       : "unknown",
            "confidence_score": 0.0,
            "confidence_level": "low",
            "top3"           : [],
            "findings"       : f"Error: {str(e)}",
            "recommendations": "Please try again or consult a doctor directly.",
            "disclaimer"     : "AI screening only. Always consult a qualified doctor.",
        }


def xray_status() -> dict:
    """Return current status of the X-ray prediction engine."""
    _load()
    return {
        "status" : "online" if _mode in ["local", "claude_api"] else "offline",
        "mode"   : _mode,
        "classes": _meta["classes"] if _meta else None,
        "accuracy": _meta.get("test_accuracy") if _meta else None,
    }


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, glob
    s = xray_status()
    print(f"\n=== X-Ray Predictor Status ===")
    print(f"Mode     : {s['mode']}")
    print(f"Status   : {s['status']}")
    print(f"Classes  : {s['classes']}")
    print(f"Accuracy : {s['accuracy']}")

    images = sys.argv[1:] or glob.glob("*.png")[:3]
    for path in images:
        print(f"\nTesting: {path}")
        with open(path, "rb") as f:
            r = predict_xray(f.read())
        if "error" in r:
            print(f"  ERROR: {r['error']}")
        else:
            print(f"  Disease    : {r['disease_display']}")
            print(f"  Confidence : {r['confidence_score']*100:.1f}% ({r['confidence_level']})")
            print(f"  Source     : {r['source']}")
