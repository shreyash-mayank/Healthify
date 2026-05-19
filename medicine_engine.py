"""
Healthify — Medicine Recognition Engine
=========================================
Uses trained models to identify medicines from:
  1. Drug name text (brand name string) → generic name
  2. Handwritten word image → generic name
  3. Full prescription analysis (Claude Vision + model)

Models:
  drug_text_classifier.pkl   — 97.99% CV accuracy
  drug_image_classifier.pkl  — 91.95% accuracy
  brand_to_generic.json      — 156 exact brand→generic mappings

Usage:
  from medicine_engine import identify_medicine, analyse_prescription
"""

import os, json, re, base64, io, warnings
import numpy as np
import joblib
warnings.filterwarnings("ignore")

BASE      = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR  = os.path.join(BASE, "checkpoints")

# ── Singleton state ───────────────────────────────────────────────────
_text_model  = None
_image_model = None
_lookup      = None
_meta        = None
_loaded      = False

IH, IW = 64, 128   # image model input size


def _load():
    global _text_model, _image_model, _lookup, _meta, _loaded
    if _loaded:
        return

    # Text model
    tp = os.path.join(CKPT_DIR, "drug_text_classifier.pkl")
    if os.path.exists(tp):
        _text_model = joblib.load(tp)
        print("[Medicine] ✅ Text classifier loaded (97.99% CV)")
    else:
        print(f"[Medicine] ⚠️  Text classifier not found at {tp}")

    # Image model
    ip = os.path.join(CKPT_DIR, "drug_image_classifier.pkl")
    if os.path.exists(ip):
        _image_model = joblib.load(ip)
        print("[Medicine] ✅ Image classifier loaded (91.95%)")
    else:
        print(f"[Medicine] ⚠️  Image classifier not found at {ip}")

    # Lookup table
    lp = os.path.join(CKPT_DIR, "brand_to_generic.json")
    if os.path.exists(lp):
        with open(lp) as f:
            _lookup = json.load(f)
        print(f"[Medicine] ✅ Lookup table loaded ({len(_lookup)} entries)")
    else:
        _lookup = {}

    # Metadata
    mp = os.path.join(CKPT_DIR, "medicine_model_metadata.json")
    if os.path.exists(mp):
        with open(mp) as f:
            _meta = json.load(f)

    _loaded = True


# ── Drug name → Generic (text input) ─────────────────────────────────
def identify_drug_text(drug_name: str) -> dict:
    """
    Identify generic name from a brand name string.
    Tries: exact lookup → lowercase lookup → text model prediction.

    Args:
        drug_name: brand name string e.g. "Azithrocin", "Napa"

    Returns:
        {
          "input"       : "Azithrocin",
          "generic_name": "Azithromycin Dihydrate",
          "confidence"  : 0.97,
          "method"      : "lookup" | "model" | "not_found",
          "all_probs"   : {"Azithromycin Dihydrate": 0.97, ...}
        }
    """
    _load()
    name = str(drug_name).strip()

    # 1. Exact lookup
    if _lookup:
        if name in _lookup:
            return {"input": name, "generic_name": _lookup[name],
                    "confidence": 1.0, "method": "exact_lookup", "all_probs": {}}
        if name.lower() in _lookup:
            return {"input": name, "generic_name": _lookup[name.lower()],
                    "confidence": 1.0, "method": "lowercase_lookup", "all_probs": {}}

        # Prefix lookup — if no exact match, try prefix
        for key, val in _lookup.items():
            if key.lower().startswith(name.lower()[:4]) and len(name) >= 4:
                pass  # don't auto-match prefix — use model instead

    # 2. Text model
    if _text_model is not None:
        try:
            proba   = _text_model.predict_proba([name])[0]
            classes = _text_model.classes_
            top_idx = np.argsort(proba)[::-1]
            top3    = {classes[i]: round(float(proba[i]), 4) for i in top_idx[:3]}
            best    = classes[top_idx[0]]
            conf    = float(proba[top_idx[0]])

            return {
                "input"       : name,
                "generic_name": best,
                "confidence"  : round(conf, 4),
                "method"      : "text_model",
                "all_probs"   : top3
            }
        except Exception as e:
            pass

    return {
        "input"       : name,
        "generic_name": "Unknown",
        "confidence"  : 0.0,
        "method"      : "not_found",
        "all_probs"   : {}
    }


# ── Handwritten word image → Generic ──────────────────────────────────
def identify_drug_image(image_bytes: bytes) -> dict:
    """
    Identify generic name from a handwritten drug name image.

    Args:
        image_bytes: raw bytes of word image (JPG/PNG)

    Returns: same structure as identify_drug_text
    """
    _load()

    if _image_model is None:
        return {"error": "Image model not loaded",
                "generic_name": "Unknown", "confidence": 0.0}

    try:
        from PIL import Image as PILImage, ImageOps, ImageEnhance, ImageFilter

        img = PILImage.open(io.BytesIO(image_bytes)).convert("L")
        if np.array(img).mean() < 128:
            img = ImageOps.invert(img)
        img = ImageEnhance.Contrast(img).enhance(2.0)
        img = img.filter(ImageFilter.SHARPEN)
        img = img.resize((IW, IH), PILImage.LANCZOS)
        feat = np.array(img, dtype=np.float32).flatten() / 255.0

        proba   = _image_model.predict_proba([feat])[0]
        classes = _image_model.classes_
        top_idx = np.argsort(proba)[::-1]
        top3    = {classes[i]: round(float(proba[i]), 4) for i in top_idx[:3]}
        best    = classes[top_idx[0]]
        conf    = float(proba[top_idx[0]])

        return {
            "input"       : "word_image",
            "generic_name": best,
            "confidence"  : round(conf, 4),
            "method"      : "image_model",
            "all_probs"   : top3
        }
    except Exception as e:
        return {"error": str(e), "generic_name": "Unknown", "confidence": 0.0}


# ── Extract drugs from prescription text ──────────────────────────────
def extract_drugs_from_text(prescription_text: str) -> list:
    """
    Extract all drug names from a prescription text and identify each.
    Uses pattern matching + lookup + text model.

    Returns list of identified drugs with generics.
    """
    _load()

    results = []
    text    = prescription_text

    # Common prescription indicators
    rx_patterns = [
        r'(?:Tab|Cap|Inj|Syp|Syr|Oint|Gel|Drop|Eye\s+Drop|Nasal|Cream)\s+([A-Z][A-Za-z0-9\-\s]{2,20})',
        r'(?:\d+\.\s+|\-\s+)([A-Z][A-Za-z0-9\-]{2,20})',
        r'([A-Z][A-Za-z0-9\-]{3,20})\s+(?:\d+mg|\d+g|\d+ml)',
    ]

    found_names = set()
    for pattern in rx_patterns:
        for match in re.finditer(pattern, text):
            name = match.group(1).strip()
            if len(name) >= 3:
                found_names.add(name)

    # Also try each word (for simple prescription lists)
    for word in text.split():
        if re.match(r'^[A-Z][A-Za-z]{2,}$', word):
            found_names.add(word)

    # Identify each found name
    seen_generics = set()
    for name in found_names:
        result = identify_drug_text(name)
        generic = result.get("generic_name", "Unknown")
        if generic != "Unknown" and result.get("confidence", 0) > 0.5:
            if generic not in seen_generics:
                seen_generics.add(generic)
                results.append({
                    "brand_name"  : name,
                    "generic_name": generic,
                    "confidence"  : result["confidence"],
                    "method"      : result["method"]
                })

    return results


# ── Full prescription analysis via Claude Vision ───────────────────────
def analyse_prescription_with_vision(image_bytes: bytes,
                                      media_type: str = "image/jpeg") -> dict:
    """
    Full prescription analysis using Claude Vision API.
    Returns structured extraction + medicine identifications.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return {"error": "Cannot be processed right now."}

    try:
        import anthropic as ant
        client = ant.Anthropic(api_key=api_key)

        prompt = """You are a medical prescription analyser.
Extract all information from this prescription and return ONLY valid JSON:
{
  "doctor_name": "",
  "doctor_specialization": "",
  "hospital_name": "",
  "date": "",
  "patient_name": "",
  "patient_age": "",
  "patient_gender": "",
  "diagnosis": [],
  "symptoms": [],
  "medicines": [
    {
      "brand_name": "",
      "dose": "",
      "frequency": "",
      "duration": "",
      "instructions": ""
    }
  ],
  "advice": "",
  "follow_up": "",
  "special_notes": ""
}
For any field not visible, use empty string or empty array.
Extract ALL medicine names exactly as written (brand names)."""

        b64 = base64.standard_b64encode(image_bytes).decode()
        resp = client.messages.create(
            model="claude-opus-4-5", max_tokens=1500,
            messages=[{"role": "user", "content": [
                {"type": "image",
                 "source": {"type": "base64",
                            "media_type": media_type,
                            "data": b64}},
                {"type": "text", "text": prompt}
            ]}]
        )

        raw = resp.content[0].text.strip()
        raw = re.sub(r'^```json\s*', '', raw)
        raw = re.sub(r'\s*```$',     '', raw).strip()
        extracted = json.loads(raw)

        # Now identify each extracted medicine
        identified = []
        for med in extracted.get("medicines", []):
            brand = med.get("brand_name", "")
            if brand:
                idf = identify_drug_text(brand)
                identified.append({
                    **med,
                    "generic_name": idf.get("generic_name", "Unknown"),
                    "identification_confidence": idf.get("confidence", 0),
                    "identification_method"    : idf.get("method", "not_found"),
                })
        extracted["medicines"]       = identified
        extracted["source"]          = "claude_vision"
        extracted["medicines_count"] = len(identified)
        return extracted

    except json.JSONDecodeError:
        return {"error": "Could not parse response", "source": "parse_error"}
    except Exception as e:
        return {"error": str(e), "source": "error"}


# ── Build prediction context from prescriptions ────────────────────────
def build_prescription_context(prescriptions: list) -> str:
    """
    Convert list of analysed prescriptions into enriched text
    for disease prediction model.
    """
    parts = []
    for rx in prescriptions:
        for cond in rx.get("diagnosis", []):
            if cond: parts.append(cond)
        for sym in rx.get("symptoms", []):
            if sym: parts.append(sym)
        for med in rx.get("medicines", []):
            generic = med.get("generic_name", "")
            if generic and generic != "Unknown":
                parts.append(f"prescribed {generic}")
    return " ".join(filter(None, parts))


# ── Status ─────────────────────────────────────────────────────────────
def medicine_engine_status() -> dict:
    _load()
    return {
        "status"        : "online" if (_text_model or _image_model) else "offline",
        "text_model"    : _text_model is not None,
        "image_model"   : _image_model is not None,
        "lookup_entries": len(_lookup) if _lookup else 0,
        "text_accuracy" : _meta["text_model"]["cv_mean"] if _meta else None,
        "image_accuracy": _meta["image_model"]["test_acc"] if _meta else None,
        "classes"       : _meta["text_model"]["classes"] if _meta else [],
    }


# ── CLI test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    s = medicine_engine_status()
    print("\n=== Medicine Engine Status ===")
    print(f"Status       : {s['status']}")
    print(f"Text model   : {s['text_model']} ({s['text_accuracy']})")
    print(f"Image model  : {s['image_model']} ({s['image_accuracy']})")
    print(f"Lookup table : {s['lookup_entries']} entries")

    print("\n=== Test: Identify drug names ===")
    test_names = [
        "Azithrocin", "Napa", "Alatrol", "Baclon",
        "Maxpro", "Telfast", "Montair", "Rivotril",
        "Ciproflox",   # partial / unknown
        "Tab Paracetamol 500mg",  # with dose
    ]
    for name in test_names:
        r = identify_drug_text(name)
        print(f"  {name:<25} → {r['generic_name']:<35} ({r['confidence']*100:.0f}% {r['method']})")

    print("\n=== Test: Extract from prescription text ===")
    sample_rx = """
    Dr. Priya Sharma, MD Medicine
    Patient: Rahul, 34M
    Diagnosis: Dengue Fever
    Tab Napa 500mg three times daily after food 5 days
    Tab Alatrol 10mg once daily for 7 days
    ORS one sachet in water 4-5 times daily
    Advice: Complete bed rest. 3L fluids daily.
    """
    drugs = extract_drugs_from_text(sample_rx)
    print(f"  Found {len(drugs)} drugs:")
    for d in drugs:
        print(f"  {d['brand_name']:<15} → {d['generic_name']}")
