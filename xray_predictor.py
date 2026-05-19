"""
X-Ray Predictor Engine
======================
Loads the trained DenseNet-121 model for chest X-ray classification.
Falls back to Claude Vision API if .pth model file is not found.

Function: predict_xray(image_bytes, media_type, symptoms="", lab="")
"""

import os
import sys
import io
import json
import base64
import re

# ── LOCAL MODEL ──────────────────────────────────────────────────────────────
CHECKPOINT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "checkpoints", "xray_densenet121.pth"
)

XRAY_CLASSES = ["pneumonia", "copd", "tuberculosis", "normal", "other"]

DISEASE_DISPLAY = {
    "pneumonia":    "Pneumonia / Lung Infection",
    "copd":         "COPD / Chronic Lung Disease",
    "tuberculosis": "Tuberculosis (Fibrosis Pattern)",
    "normal":       "Normal Chest X-Ray",
    "other":        "Other Pulmonary Condition",
}

RECOMMENDATIONS = {
    "pneumonia":    "1. See a doctor immediately.\n2. Chest X-ray + sputum culture advised.\n3. Antibiotic therapy may be required.\n4. Monitor oxygen saturation.",
    "copd":         "1. Consult a pulmonologist urgently.\n2. Spirometry (PFT) test recommended.\n3. Bronchodilator therapy may help.\n4. Avoid smoking and pollutants.",
    "tuberculosis": "1. TB NAAT/GeneXpert test urgently.\n2. Isolate to prevent spread.\n3. Report to nearest DOTS centre.\n4. Start ATT under RNTCP if confirmed.",
    "normal":       "1. Chest X-ray appears normal.\n2. If symptoms persist, repeat in 4–6 weeks.\n3. Consult a physician for clinical correlation.",
    "other":        "1. Consult a pulmonologist.\n2. Additional imaging (CT scan) may be required.\n3. Clinical correlation with symptoms advised.",
}

TORCH_AVAILABLE = False
try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as T
    TORCH_AVAILABLE = True
except (ImportError, OSError) as e:
    print(f"[xray_predictor] TORCH DISABLED: {e}")

_model = None
_model_loaded = False


def _load_model():
    global _model, _model_loaded
    if _model_loaded:
        return _model
    if not TORCH_AVAILABLE or not os.path.exists(CHECKPOINT_PATH):
        _model_loaded = True
        return None
    try:
        model = models.densenet121(pretrained=False)
        model.classifier = torch.nn.Linear(model.classifier.in_features, len(XRAY_CLASSES))
        state = torch.load(CHECKPOINT_PATH, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        model.eval()
        _model = model
        print("[xray_predictor] DenseNet-121 loaded from", CHECKPOINT_PATH)
    except Exception as e:
        print(f"[xray_predictor] WARNING: Could not load model – {e}")
        _model = None
    _model_loaded = True
    return _model


def _preprocess(image_bytes):
    if not TORCH_AVAILABLE:
        return None
    from PIL import Image

    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]),
    ])
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return transform(img).unsqueeze(0)


def _predict_local(image_bytes):
    if not TORCH_AVAILABLE:
        return None
    model = _load_model()
    if model is None:
        return None

    try:
        tensor = _preprocess(image_bytes)
        if tensor is None: return None
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().tolist()

        top3 = sorted(
            [{"disease": XRAY_CLASSES[i], "display": DISEASE_DISPLAY[XRAY_CLASSES[i]], "confidence": round(probs[i], 4)}
             for i in range(len(XRAY_CLASSES))],
            key=lambda x: -x["confidence"]
        )[:3]

        best = top3[0]
        score = best["confidence"]
        level = "high" if score >= 0.70 else ("medium" if score >= 0.40 else "low")

        return {
            "source": "local_densenet121",
            "image_type": "Chest X-Ray (PA/AP view)",
            "likely_disease": best["disease"],
            "disease_display": best["display"],
            "category": "respiratory",
            "confidence_score": round(score, 4),
            "confidence_level": level,
            "top3": top3,
            "findings": f"DenseNet-121 analysis: most probable finding is {best['display']} (confidence {score*100:.0f}%).",
            "recommendations": RECOMMENDATIONS.get(best["disease"], RECOMMENDATIONS["other"]),
            "disclaimer": "AI screening only. Consult a qualified radiologist.",
        }
    except Exception as e:
        print(f"[xray_predictor] Local inference error: {e}")
        return None


def _predict_claude(image_bytes, media_type, symptoms, lab):
    """Fallback: Claude Vision API."""
    try:
        from anthropic import Anthropic
        from dotenv import load_dotenv
        load_dotenv()

        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            return {
                "source": "unavailable",
                "error": "Cannot be processed right now.",
                "image_type": "Unknown",
                "likely_disease": "unknown",
                "disease_display": "Analysis Unavailable",
                "category": "other",
                "confidence_score": 0.0,
                "confidence_level": "low",
                "top3": [],
                "findings": "Cannot be processed right now.",
                "recommendations": "Please try again later.",
                "disclaimer": "AI screening only. Consult a qualified doctor.",
            }

        client = Anthropic(api_key=api_key)
        context = ""
        if symptoms:
            context += f"Patient symptoms: {symptoms}\n"
        if lab:
            context += f"Lab results: {lab}\n"

        prompt = f"""You are a clinical radiologist AI. Analyse this chest X-ray carefully.

{context}

Classify into ONE of these categories:
- pneumonia (consolidation, infiltration, effusion)
- copd (emphysema, pleural thickening, hyperinflation)
- tuberculosis (fibrosis, cavitation, upper lobe infiltrates)
- normal (no significant finding)
- other

Respond in EXACTLY this JSON format:
{{
  "likely_disease": "pneumonia",
  "disease_display": "Pneumonia / Lung Infection",
  "confidence_score": 0.85,
  "confidence_level": "high",
  "top3": [
    {{"disease":"pneumonia","display":"Pneumonia / Lung Infection","confidence":0.85}},
    {{"disease":"normal","display":"Normal Chest X-Ray","confidence":0.10}},
    {{"disease":"other","display":"Other Pulmonary Condition","confidence":0.05}}
  ],
  "findings": "Describe key radiological findings...",
  "recommendations": "1. Step one\\n2. Step two"
}}"""

        img_b64 = base64.standard_b64encode(image_bytes).decode()
        resp = client.messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20240620"),
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": img_b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        raw = resp.content[0].text
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        parsed = json.loads(m.group()) if m else {}
        return {
            "source": "claude_vision_api",
            "image_type": "Chest X-Ray (PA/AP view)",
            "likely_disease": parsed.get("likely_disease", "other"),
            "disease_display": parsed.get("disease_display", "Unknown"),
            "category": "respiratory",
            "confidence_score": parsed.get("confidence_score", 0.5),
            "confidence_level": parsed.get("confidence_level", "medium"),
            "top3": parsed.get("top3", []),
            "findings": parsed.get("findings", "See Claude Vision analysis."),
            "recommendations": parsed.get("recommendations", RECOMMENDATIONS["other"]),
            "disclaimer": "AI screening only. Consult a qualified radiologist.",
        }
    except Exception as e:
        return {
            "source": "error",
            "error": str(e),
            "image_type": "Chest X-Ray",
            "likely_disease": "unknown",
            "disease_display": "Analysis Failed",
            "category": "other",
            "confidence_score": 0.0,
            "confidence_level": "low",
            "top3": [],
            "findings": f"Error during analysis: {e}",
            "recommendations": "Please retry or consult a doctor.",
            "disclaimer": "AI screening only.",
        }


# ── PUBLIC API ────────────────────────────────────────────────────────────────

def predict_xray(image_bytes: bytes, media_type: str = "image/jpeg",
                 symptoms: str = "", lab: str = "") -> dict:
    """
    Primary entry point.
    Tries local DenseNet-121 first; falls back to Claude Vision API.
    """
    result = _predict_local(image_bytes)
    if result is None:
        result = _predict_claude(image_bytes, media_type, symptoms, lab)
    return result


def xray_health_check() -> dict:
    """Returns local model status."""
    loaded = _load_model()
    return {
        "mode": "local_densenet121" if (loaded is not None) else "claude_vision_fallback",
        "model_path": CHECKPOINT_PATH if os.path.exists(CHECKPOINT_PATH) else "MISSING"
    }
