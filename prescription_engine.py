"""
Healthify — Prescription & Lab Report Reader Engine
=====================================================
Integrates:
  1. Drug name recognition  (TF-IDF model + lookup table)
  2. Claude Vision API      (full prescription extraction)
  3. OCR fallback           (Tesseract for low-quality images)
  4. Disease prediction     (feeds into healthai_predict)
  5. Lab value interpreter  (reference range database)

Models required in checkpoints/:
  drug_text_classifier.pkl
  drug_image_classifier.pkl
  brand_to_generic.json
  medicine_model_metadata.json

Usage:
  from prescription_engine import process_document, get_engine_status
"""

import os, json, re, base64, io, time, warnings
import numpy as np
import joblib
warnings.filterwarnings("ignore")

BASE     = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(BASE, "checkpoints")

# ── Singleton state ───────────────────────────────────────────────────
_text_clf = _img_clf = _lookup = _meta = None
_loaded   = False

# ── Lab reference ranges ──────────────────────────────────────────────
LAB_RANGES = {
    "Haemoglobin":          {"unit":"g/dL",  "male":[13.5,17.5], "female":[12.0,15.5], "crit_low":7.0,  "crit_high":20.0},
    "WBC":                  {"unit":"/μL",   "range":[4000,11000],   "crit_low":2000,  "crit_high":30000},
    "Platelet Count":       {"unit":"/μL",   "range":[150000,400000],"crit_low":20000, "crit_high":1000000},
    "Platelet":             {"unit":"/μL",   "range":[150000,400000],"crit_low":20000, "crit_high":1000000},
    "Neutrophils":          {"unit":"%",     "range":[50,70]},
    "Lymphocytes":          {"unit":"%",     "range":[20,40]},
    "ESR":                  {"unit":"mm/hr", "male":[0,15],      "female":[0,20]},
    "Serum Creatinine":     {"unit":"mg/dL", "male":[0.7,1.3],   "female":[0.6,1.1],  "crit_high":10.0},
    "Blood Urea":           {"unit":"mg/dL", "range":[10,50],    "crit_high":200},
    "Serum Sodium":         {"unit":"mEq/L", "range":[136,145],  "crit_low":120,   "crit_high":160},
    "Serum Potassium":      {"unit":"mEq/L", "range":[3.5,5.0],  "crit_low":2.5,   "crit_high":6.5},
    "Fasting Blood Sugar":  {"unit":"mg/dL", "range":[70,110],   "crit_low":40,    "crit_high":500},
    "Random Blood Sugar":   {"unit":"mg/dL", "range":[70,140],   "crit_high":600},
    "HbA1c":                {"unit":"%",     "range":[4.0,5.7]},
    "SGPT":                 {"unit":"U/L",   "range":[7,56],     "crit_high":1000},
    "SGOT":                 {"unit":"U/L",   "range":[10,40],    "crit_high":1000},
    "Serum Bilirubin Total":{"unit":"mg/dL", "range":[0.3,1.2],  "crit_high":20.0},
    "CRP":                  {"unit":"mg/L",  "range":[0,10],     "crit_high":200},
    "TSH":                  {"unit":"mIU/L", "range":[0.4,4.0]},
    "Urine Protein":        {"unit":"",      "normal":"Absent"},
    "NS1 Antigen":          {"unit":"",      "normal":"Negative"},
    "Malaria RDT":          {"unit":"",      "normal":"Negative"},
    "AFB Smear":            {"unit":"",      "normal":"Negative"},
    "CBNAAT":               {"unit":"",      "normal":"MTB not detected"},
    "HbsAg":                {"unit":"",      "normal":"Non-Reactive"},
    "Dengue IgM":           {"unit":"",      "normal":"Negative"},
}

# ── Generic → disease context mapping ────────────────────────────────
DRUG_DISEASE_CONTEXT = {
    "Paracetamol"              : ["fever","dengue","viral fever","malaria","pain"],
    "Cetirizine Hydrochloride" : ["allergy","urticaria","chikungunya"],
    "Fexofenadine Hydrochloride":["allergy","urticaria","chikungunya"],
    "Azithromycin Dihydrate"   : ["pneumonia","respiratory infection","typhoid"],
    "Metronidazole"            : ["dysentery","giardia","anaerobic infection"],
    "Montelukast Sodium"       : ["asthma","allergic rhinitis","copd"],
    "Esomeprazole"             : ["peptic ulcer","GERD","acid reflux"],
    "Baclofen"                 : ["spasticity","neurological","muscle spasm"],
    "Clonazepam"               : ["epilepsy","seizures","anxiety"],
    "Fluconazole"              : ["fungal infection","candidiasis"],
    "Ketoconazole (Tablet)"    : ["fungal infection","dermatophytosis"],
    "Vitamin B Complex + Zinc" : ["nutritional deficiency","weakness","neuropathy"],
}

# ── Blacklist for drug extraction ─────────────────────────────────────
BLACKLIST = {
    "fever","patient","doctor","hospital","clinic","diagnosis","advice",
    "complete","bed","rest","avoid","follow","check","daily","times",
    "after","before","food","water","tablet","capsule","injection","syrup",
    "once","twice","three","four","five","morning","evening","night",
    "days","weeks","month","take","give","use","apply","drops","review",
    "dengue","malaria","asthma","stroke","epilepsy","migraine","date",
    "pneumonia","tuberculosis","copd","diabetes","infection","allergy",
    "monday","tuesday","report","minimum","maximum","thrombocytopenia",
    "name","age","male","female","weight","height","blood","pressure",
    "sugar","urine","serum","count","test","result","normal","report",
}


# ── Loader ────────────────────────────────────────────────────────────
def _load():
    global _text_clf, _img_clf, _lookup, _meta, _loaded
    if _loaded:
        return

    tp = os.path.join(CKPT_DIR, "drug_text_classifier.pkl")
    if os.path.exists(tp):
        _text_clf = joblib.load(tp)

    ip = os.path.join(CKPT_DIR, "drug_image_classifier.pkl")
    if os.path.exists(ip):
        _img_clf = joblib.load(ip)

    lp = os.path.join(CKPT_DIR, "brand_to_generic.json")
    if os.path.exists(lp):
        with open(lp) as f:
            _lookup = json.load(f)
    else:
        _lookup = {}

    mp = os.path.join(CKPT_DIR, "medicine_model_metadata.json")
    if os.path.exists(mp):
        with open(mp) as f:
            _meta = json.load(f)

    _loaded = True


# ── Drug identification ───────────────────────────────────────────────
def identify_drug(name: str, min_conf: float = 0.60) -> dict:
    """Identify generic name from brand name string."""
    _load()
    clean = re.sub(r'[^A-Za-z0-9\-]', '', name).strip()
    if not clean:
        return {"brand": name, "generic": "Unknown",
                "confidence": 0.0, "method": "empty"}

    # 1. Exact lookup
    for key in [clean, clean.lower(), name.strip(), name.strip().lower()]:
        if key in _lookup:
            return {"brand": name, "generic": _lookup[key],
                    "confidence": 1.0, "method": "exact_lookup"}

    # 2. Prefix lookup (≥4 chars)
    if len(clean) >= 4:
        for key, val in _lookup.items():
            if key.lower().startswith(clean.lower()):
                return {"brand": name, "generic": val,
                        "confidence": 0.92, "method": "prefix_lookup"}

    # 3. Text model
    if _text_clf is not None:
        try:
            proba   = _text_clf.predict_proba([clean])[0]
            classes = _text_clf.classes_
            idx     = int(np.argmax(proba))
            conf    = float(proba[idx])
            if conf >= min_conf:
                return {"brand": name, "generic": classes[idx],
                        "confidence": round(conf, 4), "method": "text_model"}
        except Exception:
            pass

    return {"brand": name, "generic": "Unknown",
            "confidence": 0.0, "method": "not_found"}


# ── Lab value interpretation ──────────────────────────────────────────
def interpret_lab_value(test: str, value: str, unit: str = "",
                         gender: str = "male") -> dict:
    """Classify a lab result as normal/low/high/critical."""
    info = None
    test_clean = test.strip()

    # Fuzzy match test name
    for key in LAB_RANGES:
        if key.lower() in test_clean.lower() or test_clean.lower() in key.lower():
            info = LAB_RANGES[key]
            break

    if info is None:
        return {"test": test, "value": value, "status": "unknown",
                "flag": "", "interpretation": "Reference range not available"}

    # Qualitative tests (Negative/Positive)
    if "normal" in info:
        is_abnormal = value.lower() not in [info["normal"].lower(),
                                             "absent", "non-reactive",
                                             "negative", "not detected"]
        status = "abnormal" if is_abnormal else "normal"
        flag   = "ABNORMAL" if is_abnormal else ""
        return {"test": test, "value": value, "status": status,
                "flag": flag, "normal_value": info["normal"],
                "interpretation": f"Expected: {info['normal']}"}

    # Quantitative tests
    try:
        num_val = float(re.sub(r'[^0-9.\-]', '', value))
    except ValueError:
        return {"test": test, "value": value, "status": "unknown",
                "flag": "", "interpretation": "Could not parse numeric value"}

    ref = info.get("range") or info.get(gender, info.get("male", [0, 9999]))
    lo, hi = float(ref[0]), float(ref[1])

    crit_lo = info.get("crit_low")
    crit_hi = info.get("crit_high")

    if crit_lo is not None and num_val < crit_lo:
        status, flag = "critical", "CRITICAL LOW"
    elif crit_hi is not None and num_val > crit_hi:
        status, flag = "critical", "CRITICAL HIGH"
    elif num_val < lo:
        status, flag = "low", "L"
    elif num_val > hi:
        status, flag = "high", "H"
    else:
        status, flag = "normal", ""

    return {
        "test"          : test,
        "value"         : value,
        "unit"          : unit or info.get("unit", ""),
        "normal_range"  : f"{lo}–{hi}",
        "status"        : status,
        "flag"          : flag,
        "interpretation": (
            f"{'CRITICAL: ' if status=='critical' else ''}"
            f"{'Below' if 'low' in status else 'Above' if status in ['high'] else 'Within'} "
            f"normal range ({lo}–{hi} {unit or info.get('unit','')})"
            if status != "normal" else
            f"Normal ({lo}–{hi} {unit or info.get('unit','')})"
        )
    }


# ── Smart drug extraction from text ──────────────────────────────────
def extract_medicines_from_text(text: str, min_conf: float = 0.60) -> list:
    """Extract and identify all medicines from prescription text."""
    _load()
    found = {}   # generic → best result

    patterns = [
        r'(?:Tab|Cap|Inj|Syp|Syr|Oint|Cream|Gel|Drop|Eye\s+Drop)\s+([A-Z][A-Za-z0-9\-]+)',
        r'(?:\d+\.\s+)(?:Tab\s+|Cap\s+|Inj\s+)?([A-Z][A-Za-z]{3,20})\s+\d',
        r'([A-Z][A-Za-z]{3,20})\s+\d+\s*(?:mg|ml|g|mcg|IU)',
    ]

    candidates = set()
    for pat in patterns:
        for m in re.finditer(pat, text):
            candidates.add(m.group(1).strip())
    for word in re.findall(r'\b[A-Z][a-z]{3,15}\b', text):
        if word.lower() not in BLACKLIST:
            candidates.add(word)

    for name in candidates:
        if name.lower() in BLACKLIST:
            continue
        result = identify_drug(name, min_conf)
        if result["generic"] != "Unknown":
            g = result["generic"]
            if g not in found or result["confidence"] > found[g]["confidence"]:
                found[g] = {
                    "brand_name"     : name,
                    "generic_name"   : g,
                    "confidence"     : result["confidence"],
                    "method"         : result["method"],
                    "disease_context": DRUG_DISEASE_CONTEXT.get(g, []),
                }

    return list(found.values())


# ── Claude Vision extraction ──────────────────────────────────────────
def _claude_extract(image_bytes: bytes, media_type: str,
                    doc_type: str = "prescription") -> dict:
    """Extract structured data from document image using Claude Vision."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return {"error": "Cannot be processed right now."}

    try:
        import anthropic as ant
        client = ant.Anthropic(api_key=api_key)

        if doc_type == "lab_report":
            prompt = """Extract ALL data from this lab report. Return ONLY valid JSON:
{
  "lab_name": "",
  "date": "",
  "patient_name": "",
  "patient_age": "",
  "patient_gender": "",
  "referring_doctor": "",
  "lab_values": [
    {"test": "", "value": "", "unit": "", "normal_range": "", "flag": ""}
  ],
  "report_type": "lab_report"
}"""
        else:
            prompt = """Extract ALL data from this prescription. Return ONLY valid JSON:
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
    {"brand_name": "", "dose": "", "frequency": "", "duration": "", "instructions": ""}
  ],
  "advice": "",
  "follow_up": "",
  "report_type": "prescription"
}"""

        b64  = base64.standard_b64encode(image_bytes).decode()
        resp = client.messages.create(
            model="claude-opus-4-5", max_tokens=2000,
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
        return json.loads(raw)

    except json.JSONDecodeError:
        return {"error": "JSON parse failed", "raw": raw[:300] if 'raw' in dir() else ""}
    except Exception as e:
        return {"error": str(e)}


# ── OCR fallback ──────────────────────────────────────────────────────
def _ocr_extract(image_bytes: bytes) -> str:
    """Extract raw text using Tesseract OCR."""
    try:
        import pytesseract
        from PIL import Image as PILImage, ImageEnhance, ImageFilter, ImageOps
        
        # Windows Path Auto-Config
        if os.name == 'nt' and not getattr(pytesseract.pytesseract, 'tesseract_cmd', None):
            common_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                os.path.join(os.environ.get("LOCALAPPDATA", ""), "Tesseract-OCR", "tesseract.exe")
            ]
            for p in common_paths:
                if os.path.exists(p):
                    pytesseract.pytesseract.tesseract_cmd = p
                    break

        img = PILImage.open(io.BytesIO(image_bytes)).convert("L")
        arr = np.array(img)
        if arr.mean() < 128:
            img = ImageOps.invert(img)
        img = ImageEnhance.Contrast(img).enhance(1.8)
        img = img.filter(ImageFilter.SHARPEN)
        return pytesseract.image_to_string(img, config="--oem 3 --psm 6")
    except Exception:
        return ""


# ── PDF → image ───────────────────────────────────────────────────────
def _pdf_to_image(pdf_bytes: bytes) -> tuple:
    """Convert first PDF page to PNG bytes."""
    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(2, 2))
        return pix.tobytes("png"), "image/png"
    except Exception:
        return pdf_bytes, "application/pdf"


# ── Main processing pipeline ──────────────────────────────────────────
def process_document(file_bytes: bytes,
                      media_type: str,
                      filename:   str = "") -> dict:
    """
    Complete document processing pipeline.

    1. PDF → convert to image
    2. Detect document type
    3. Claude Vision → structured extraction
    4. Identify each medicine → generic name
    5. Interpret each lab value → normal/low/high/critical
    6. Build disease prediction context
    7. Return complete structured record

    Args:
        file_bytes : raw bytes of uploaded file
        media_type : MIME type
        filename   : original filename

    Returns: complete health record dict ready for storage
    """
    _load()
    t0 = time.time()

    # ── Convert PDF ───────────────────────────────────────────────────
    if media_type == "application/pdf":
        file_bytes, media_type = _pdf_to_image(file_bytes)

    # ── Detect doc type from filename / content ───────────────────────
    fname_lower = filename.lower()
    if any(w in fname_lower for w in ["lab","report","result","blood","urine","test"]):
        doc_type = "lab_report"
    elif any(w in fname_lower for w in ["rx","prescription","rx"]):
        doc_type = "prescription"
    else:
        doc_type = "prescription"   # default

    # ── Primary: Claude Vision ────────────────────────────────────────
    extracted = _claude_extract(file_bytes, media_type, doc_type)
    source    = "claude_vision"

    # ── Fallback: OCR + text analysis ────────────────────────────────
    if "error" in extracted:
        raw_text  = _ocr_extract(file_bytes)
        source    = "ocr_fallback"
        extracted = {
            "report_type"  : doc_type,
            "raw_text"     : raw_text[:500],
            "medicines"    : [],
            "lab_values"   : [],
            "diagnosis"    : [],
            "symptoms"     : [],
            "doctor_name"  : "",
            "hospital_name": "",
            "patient_name" : "",
            "date"         : "",
        }
        # Try to extract medicines from raw OCR text
        raw_meds = extract_medicines_from_text(raw_text)
        extracted["medicines"] = [
            {"brand_name": m["brand_name"], "dose": "", "frequency": "",
             "duration": "", "instructions": ""} for m in raw_meds
        ]

    # ── Identify medicines → generics ─────────────────────────────────
    identified_meds = []
    all_disease_ctx  = []

    for med in extracted.get("medicines", []):
        brand  = med.get("brand_name", "").strip()
        if not brand:
            continue
        result = identify_drug(brand)
        generic= result["generic"]
        ctx    = DRUG_DISEASE_CONTEXT.get(generic, [])
        all_disease_ctx.extend(ctx)
        identified_meds.append({
            **med,
            "generic_name"          : generic,
            "id_confidence"         : result["confidence"],
            "id_method"             : result["method"],
            "disease_context"       : ctx,
        })

    extracted["medicines"] = identified_meds

    # ── Interpret lab values ──────────────────────────────────────────
    gender      = extracted.get("patient_gender", "male").lower()
    gender      = "male" if "m" in gender else "female"
    interpreted_labs = []
    health_flags     = []

    for lab in extracted.get("lab_values", []):
        test   = lab.get("test", "")
        value  = lab.get("value", "")
        unit   = lab.get("unit", "")
        interp = interpret_lab_value(test, value, unit, gender)
        merged = {**lab, **interp}
        interpreted_labs.append(merged)
        if interp["status"] in ["critical", "high", "low", "abnormal"]:
            health_flags.append(
                f"{interp['flag'] or interp['status'].upper()}: "
                f"{test} = {value} {unit} — {interp['interpretation']}"
            )

    extracted["lab_values"]   = interpreted_labs
    extracted["health_flags"] = health_flags

    # ── Build disease prediction context ─────────────────────────────
    ctx_parts = []
    ctx_parts.extend(extracted.get("diagnosis", []))
    ctx_parts.extend(extracted.get("symptoms", []))
    ctx_parts.extend(all_disease_ctx)
    for lab in interpreted_labs:
        if lab["status"] in ["low", "high", "critical", "abnormal"]:
            ctx_parts.append(
                f"{lab.get('test','')} {lab.get('value','')} {lab.get('status','')}"
            )

    # ── Determine urgency ─────────────────────────────────────────────
    urgency = "low"
    if any("CRITICAL" in f for f in health_flags):
        urgency = "emergency"
    elif len(health_flags) > 2:
        urgency = "high"
    elif health_flags:
        urgency = "medium"

    # ── Build summary ─────────────────────────────────────────────────
    conditions   = extracted.get("diagnosis", [])
    med_names    = [m.get("generic_name","") for m in identified_meds if m.get("generic_name","") != "Unknown"]
    abnormal_cnt = len([l for l in interpreted_labs if l["status"] not in ["normal","unknown"]])

    summary_parts = []
    if conditions:
        summary_parts.append(f"Diagnosis: {', '.join(conditions)}.")
    if med_names:
        summary_parts.append(f"{len(med_names)} medication(s) prescribed: {', '.join(med_names[:3])}{'...' if len(med_names)>3 else ''}.")
    if abnormal_cnt:
        summary_parts.append(f"{abnormal_cnt} abnormal lab value(s) detected.")
    if health_flags:
        summary_parts.append(f"Attention required: {health_flags[0]}")

    summary = " ".join(summary_parts) or "Document processed successfully."

    # ── Compile final record ──────────────────────────────────────────
    record = {
        "record_id"         : f"rec_{int(t0 * 1000)}",
        "uploaded_at"       : _iso_now(),
        "source"            : source,
        "original_filename" : filename,
        "file_type"         : media_type,
        "report_type"       : extracted.get("report_type", doc_type),
        "document_date"     : extracted.get("date", ""),
        "doctor_name"       : extracted.get("doctor_name", ""),
        "doctor_specialization": extracted.get("doctor_specialization", ""),
        "hospital_name"     : extracted.get("hospital_name", ""),
        "patient_name"      : extracted.get("patient_name", ""),
        "patient_age"       : extracted.get("patient_age", ""),
        "patient_gender"    : extracted.get("patient_gender", ""),
        "diagnosed_conditions": extracted.get("diagnosis", []),
        "symptoms_mentioned": extracted.get("symptoms", []),
        "medicines"         : identified_meds,
        "lab_values"        : interpreted_labs,
        "advice"            : extracted.get("advice", ""),
        "follow_up"         : extracted.get("follow_up", ""),
        "health_flags"      : health_flags,
        "abnormal_lab_count": abnormal_cnt,
        "summary"           : summary,
        "urgency_level"     : urgency,
        "prediction_context": " ".join(filter(None, ctx_parts)),
        "processing_time_ms": int((time.time() - t0) * 1000),
    }

    return record


def build_prediction_context(records: list) -> str:
    """Merge multiple records into enriched text for disease prediction."""
    parts = []
    for r in records:
        parts.extend(r.get("diagnosed_conditions", []))
        parts.extend(r.get("symptoms_mentioned", []))
        parts.append(r.get("prediction_context", ""))
        for lab in r.get("lab_values", []):
            if lab.get("status") in ["low","high","critical","abnormal"]:
                parts.append(
                    f"{lab.get('test','')} {lab.get('value','')} {lab.get('status','')}"
                )
    return " ".join(filter(None, parts))


def _iso_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def get_engine_status() -> dict:
    _load()
    return {
        "status"          : "online" if _text_clf else "degraded",
        "text_model"      : _text_clf is not None,
        "image_model"     : _img_clf is not None,
        "lookup_entries"  : len(_lookup) if _lookup else 0,
        "lab_tests_db"    : len(LAB_RANGES),
        "text_accuracy"   : _meta["text_model"]["cv_mean"] if _meta else None,
        "image_accuracy"  : _meta["image_model"]["test_acc"] if _meta else None,
        "supported_types" : ["image/jpeg","image/png","image/webp","application/pdf"],
        "claude_vision"   : bool(os.environ.get("ANTHROPIC_API_KEY")),
    }


# ── CLI test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    s = get_engine_status()
    print("\n=== Prescription Engine Status ===")
    for k, v in s.items():
        print(f"  {k:<22}: {v}")

    print("\n=== Drug Identification Test ===")
    for name in ["Napa","Alatrol","Maxpro","Montair","Azith","Flagyl","Rivotril"]:
        r = identify_drug(name)
        print(f"  {name:<15} → {r['generic']:<40} ({r['confidence']*100:.0f}% {r['method']})")

    print("\n=== Lab Interpretation Test ===")
    tests = [
        ("Platelet Count", "42000", "/μL", "male"),
        ("Haemoglobin",    "11.2",  "g/dL","female"),
        ("NS1 Antigen",    "Positive", "",  "male"),
        ("WBC",            "5800",  "/μL", "male"),
        ("SGPT",           "320",   "U/L", "male"),
    ]
    for test, val, unit, gender in tests:
        r = interpret_lab_value(test, val, unit, gender)
        flag = f"[{r['flag']}]" if r['flag'] else "[NORMAL]"
        print(f"  {test:<22} {val:<10} {flag:<15} {r['interpretation'][:50]}")
