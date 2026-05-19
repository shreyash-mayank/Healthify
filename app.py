import os
import sys
import io

# --- FIX: Windows Emoji Crash (UnicodeEncodeError) ---
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding and sys.stderr.encoding.lower() != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__)
CORS(app)

ALLOWED = {"image/jpeg", "image/png", "image/webp"}
MAX_BYTES = 5 * 1024 * 1024

# --- SAFE IMPORTS ---
try:
    from healthai_predict import predict
    TEXT_ONLINE = True
except Exception as e:
    TEXT_ONLINE = False
    print(f"[WARN] healthai_predict failed: {e}")

try:
    from cross_questions_engine import get_cross_questions, refine_with_answers
    CROSSCHECK_ONLINE = True
except Exception as e:
    CROSSCHECK_ONLINE = False
    print(f"[WARN] cross_questions_engine failed: {e}")

try:
    from xray_predict_v2 import predict_xray, xray_status
    XRAY_ONLINE = True
except Exception as e:
    XRAY_ONLINE = False
    print(f"[WARN] xray_predict_v2 failed: {e}")

try:
    from chatbot_engine import (
        chat as chatbot_chat,
        get_suggested_questions
    )
    CHAT_ONLINE = True
except Exception as _chat_err:
    CHAT_ONLINE = False
    print(f"[WARN] Chat engine: {_chat_err}")

try:
    from ocr_engine import (
        process_health_document,
        build_prediction_context
    )
    OCR_ONLINE = True
except Exception as _ocr_err:
    OCR_ONLINE = False
    print(f"[WARN] OCR engine: {_ocr_err}")

ALLOWED_DOC_TYPES = {
    "image/jpeg","image/png","image/webp","application/pdf"
}
MAX_DOC_BYTES = 10 * 1024 * 1024

try:
    from prescription_engine import (
        process_document,
        build_prediction_context,
        identify_drug,
        interpret_lab_value,
        extract_medicines_from_text,
        get_engine_status,
    )
    RX_ONLINE = True
except Exception as _rx_err:
    RX_ONLINE = False
    print(f"[WARN] Prescription engine: {_rx_err}")

ALLOWED_RX_TYPES = {
    "image/jpeg","image/png","image/webp","application/pdf"
}
MAX_RX_BYTES = 10 * 1024 * 1024


def validate_image(f):
    if f.content_type not in ALLOWED:
        raise ValueError("Invalid format. Use JPEG, PNG, or WEBP.")
    img_bytes = f.read()
    if len(img_bytes) > MAX_BYTES:
        raise ValueError("File exceeds 5MB limit.")
    return img_bytes, f.content_type


# 1. GET /health
@app.route("/health", methods=["GET"])
def health():
    xray_stat = xray_status() if XRAY_ONLINE else {}
    return jsonify({
        "status": "online",
        "version": "v7",
        "text_model": "online" if TEXT_ONLINE else "offline",
        "xray_model": "online" if XRAY_ONLINE else "offline",
        "xray_source": xray_stat.get("mode", "unknown"),
        "diseases": len(xray_stat.get("classes", [])) if xray_stat.get("classes") else 0,
        "xray_accuracy": xray_stat.get("accuracy", "unknown"),
        "chat": "online" if CHAT_ONLINE else "offline",
        "ocr": "online" if OCR_ONLINE else "offline",
        "prescription_engine": "online" if RX_ONLINE else "offline"
    })

# 2. POST /predict
@app.route("/predict", methods=["POST"])
def route_predict():
    if not TEXT_ONLINE:
        return jsonify({"error": "Text AI engine offline"}), 503
    data = request.json or {}
    sym = data.get("symptoms", "")
    if not sym:
        return jsonify({"error": "Missing symptoms"}), 400
    try:
        return jsonify(predict(sym))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 3. POST /predict/with-crosscheck
@app.route("/predict/with-crosscheck", methods=["POST"])
def route_predict_crosscheck():
    if not TEXT_ONLINE or not CROSSCHECK_ONLINE:
        return jsonify({"error": "Core and Cross-check engines must be online"}), 503
    data = request.json or {}
    sym = data.get("symptoms", "")
    if not sym:
        return jsonify({"error": "Missing symptoms"}), 400
    try:
        res = predict(sym)
        res["cross_check"] = get_cross_questions(res.get("top3", []), 0.50)
        res["original_symptoms"] = sym
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 4. POST /predict/refine
@app.route("/predict/refine", methods=["POST"])
def route_predict_refine():
    if not CROSSCHECK_ONLINE:
        return jsonify({"error": "Cross-check engine offline"}), 503
    data = request.json or {}
    ans = data.get("answers", {})
    top3 = data.get("top3", [])
    orig = data.get("original_symptoms", "")
    try:
        return jsonify(refine_with_answers(top3, ans, orig))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 5. POST /predict/xray
@app.route("/predict/xray", methods=["POST"])
def route_predict_xray_raw():
    if not XRAY_ONLINE:
        return jsonify({"error": "X-Ray AI engine offline"}), 503
    
    if "image" not in request.files:
        return jsonify({"error": "Missing image file"}), 400
        
    symptoms = request.form.get("symptoms", "").strip()
    lab = request.form.get("lab", "").strip()
    
    try:
        img_bytes, mime_type = validate_image(request.files["image"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        xr = predict_xray(img_bytes, media_type=mime_type, symptoms=symptoms, lab=lab)
        if (symptoms or lab) and TEXT_ONLINE:
            xr["text_prediction"] = predict(f"{symptoms} {lab}".strip())
        return jsonify(xr)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 6. POST /predict/image  (MAIN SMART ENDPOINT)
@app.route("/predict/image", methods=["POST"])
def route_predict_image_smart():
    symptoms = request.form.get("symptoms", "").strip()
    lab = request.form.get("lab", "").strip()
    has_image = "image" in request.files
    has_text = bool(symptoms or lab)
    
    if has_image:
        if not XRAY_ONLINE:
            return jsonify({"error": "X-Ray AI engine is offline"}), 503
        
        try:
            img_bytes, mime_type = validate_image(request.files["image"])
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
            
        try:
            xray = predict_xray(img_bytes, mime_type, symptoms, lab)
            text = None
            if has_text and TEXT_ONLINE:
                text = predict(f"{symptoms} {lab}".strip())
                
            mode = "image+text" if text else "image_only"
            
            top_disease = xray.get("likely_disease", "unknown")
            top_display = xray.get("disease_display", "unknown")
            top_confidence = xray.get("confidence_score", 0.0)
            category = xray.get("category", "unknown")
            
            combined_summary = ""
            if mode == "image+text":
                t_disease = text.get("disease", "")
                t_display = text.get("display", "")
                x_fam = top_disease.split('_')[0].lower() if top_disease else ""
                t_fam = t_disease.split('_')[0].lower() if t_disease else ""
                
                if x_fam and x_fam == t_fam:
                    combined_summary = f"Both X-ray and symptoms agree: {top_display}."
                else:
                    combined_summary = f"X-ray suggests {top_display}, symptoms suggest {t_display}. See a doctor."
                    
            return jsonify({
                "mode": mode,
                "image_analysis": xray,
                "text_prediction": text,
                "top_disease": top_disease,
                "top_display": top_display,
                "top_confidence": top_confidence,
                "category": category,
                "combined_summary": combined_summary
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500
            
    elif has_text:
        if not TEXT_ONLINE or not CROSSCHECK_ONLINE:
            return jsonify({"error": "Core text and crosscheck engines must be online"}), 503
        try:
            combined = f"{symptoms} {lab}".strip()
            result = predict(combined)
            result["cross_check"] = get_cross_questions(result.get("top3", []), 0.50)
            result["original_symptoms"] = combined
            result["mode"] = "text_only"
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
            
    else:
        return jsonify({"error": "No input provided"}), 400

# ==========================================
# FEATURE 1: OCR HEALTH READER
# ==========================================
from ocr_engine import extract_text_from_image, extract_text_from_pdf, analyse_health_document

ALLOWED_DOC = {"image/jpeg","image/png","image/webp","application/pdf"}
MAX_DOC_MB  = 10 * 1024 * 1024

@app.route("/records/upload", methods=["POST"])
def upload_record():
    if "file" not in request.files:
        return jsonify({"error":"No file provided"}), 400
    f = request.files["file"]
    if f.content_type not in ALLOWED_DOC:
        return jsonify({"error":"Unsupported file type"}), 400
    data = f.read()
    if len(data) > MAX_DOC_MB:
        return jsonify({"error":"File too large (max 10MB)"}), 400

    is_pdf = f.content_type == "application/pdf"
    raw_text = (extract_text_from_pdf(data) if is_pdf else extract_text_from_image(data))

    img_bytes = None if is_pdf else data
    media_type = f.content_type if not is_pdf else None

    result = analyse_health_document(raw_text, img_bytes, media_type)
    result["raw_text"] = raw_text[:500]
    result["file_type"] = f.content_type
    return jsonify(result)

@app.route("/records/predict-from-history", methods=["POST"])
def predict_from_records():
    data = request.get_json(force=True, silent=True) or {}
    records = data.get("records", [])
    if not records:
        return jsonify({"error":"No records provided"}), 400

    enriched = ""
    for r in records:
        conditions = r.get("diagnosed_conditions", [])
        symptoms   = r.get("symptoms_mentioned", [])
        labs       = r.get("lab_values", [])
        enriched  += " ".join(conditions + symptoms)
        enriched  += " ".join(f"{l['test']} {l['value']} {l['status']}" for l in labs if l.get("status") != "normal")
        enriched  += " "

    from healthai_predict_v5 import predict
    result = predict(enriched.strip())
    result["source"] = "health_records"
    result["records_analysed"] = len(records)
    return jsonify(result)

# ==========================================
# FEATURE 2: AI HEALTH CHATBOT
# ==========================================

@app.route("/chat", methods=["POST"])
def chat_route():
    if not CHAT_ONLINE:
        return jsonify({"error": "Cannot be processed right now"}), 503
    data     = request.get_json(force=True, silent=True) or {}
    messages = data.get("messages", [])
    if not messages:
        return jsonify({"error": "No messages provided"}), 400
    result = chatbot_chat(
        messages,
        data.get("health_context", None),
        data.get("incognito", False)
    )
    return jsonify(result)

@app.route("/chat/suggestions", methods=["POST"])
def chat_suggestions():
    data = request.get_json(force=True, silent=True) or {}
    if CHAT_ONLINE:
        suggestions = get_suggested_questions(data.get("health_context"))
    else:
        suggestions = [
            "What does my diagnosis mean?",
            "What foods should I avoid?",
            "When should I see a doctor?",
            "Explain my lab report"
        ]
    return jsonify({"suggestions": suggestions})

@app.route("/chat/status", methods=["GET"])
def chat_status():
    import os
    return jsonify({
        "online":   CHAT_ONLINE,
        "api_key":  bool(os.environ.get("ANTHROPIC_API_KEY")),
        "engine":   "claude-opus-4-5"
    })

# ==========================================
# FEATURE 5: NUTRITION PLANNER
# ==========================================
from nutrition_engine import generate_meal_plan

@app.route("/nutrition/plan", methods=["POST"])
def nutrition_plan():
    d = request.get_json(force=True, silent=True) or {}
    plan = generate_meal_plan(
        budget_per_day = d.get("budget", 100),
        diet_type      = d.get("diet_type", "vegetarian"),
        conditions     = d.get("conditions", []),
        days           = d.get("days", 7),
        region         = d.get("region", "North India")
    )
    return jsonify(plan)





@app.route("/records/ocr-status", methods=["GET"])
def ocr_status():
    try:
        import pytesseract
        ocr_ok = True
    except Exception:
        ocr_ok = False
    try:
        import fitz
        pdf_ok = True
    except Exception:
        pdf_ok = False
    return jsonify({
        "ocr_engine"      : "online" if OCR_ONLINE else "offline",
        "tesseract"       : ocr_ok,
        "pdf_support"     : pdf_ok,
        "vision_api"      : bool(os.environ.get("ANTHROPIC_API_KEY")),
        "max_file_mb"     : 10,
        "supported_types" : list(ALLOWED_DOC_TYPES)
    })


@app.route("/rx/upload", methods=["POST"])
def rx_upload():
    if not RX_ONLINE:
        return jsonify({"error":"Prescription engine offline"}), 503
    if "file" not in request.files:
        return jsonify({"error":"No file provided"}), 400
    f  = request.files["file"]
    ct = f.content_type or ""
    ext= f.filename.lower().rsplit(".",1)[-1] if "." in f.filename else ""
    ext_map = {"jpg":"image/jpeg","jpeg":"image/jpeg",
               "png":"image/png","webp":"image/webp",
               "pdf":"application/pdf"}
    if not ct or ct=="application/octet-stream":
        ct = ext_map.get(ext,"image/jpeg")
    if ct not in ALLOWED_RX_TYPES:
        return jsonify({"error":f"Unsupported type: {ct}"}), 400
    data = f.read()
    if len(data) > MAX_RX_BYTES:
        return jsonify({"error":"File too large. Max 10MB."}), 400
    result = process_document(data, ct, f.filename)
    return jsonify(result)


@app.route("/rx/predict", methods=["POST"])
def rx_predict():
    body    = request.get_json(force=True, silent=True) or {}
    records = body.get("records", [])
    if not records:
        return jsonify({"error":"No records provided"}), 400
    if RX_ONLINE:
        enriched = build_prediction_context(records)
    else:
        parts = []
        for r in records:
            parts.extend(r.get("diagnosed_conditions",[]))
            parts.extend(r.get("symptoms_mentioned",[]))
        enriched = " ".join(filter(None, parts))
    if not enriched.strip():
        return jsonify({"error":"No clinical data in records"}), 400
    try:
        from healthai_predict import predict
        result = predict(enriched.strip())
        result["source"]       = "health_records"
        result["records_used"] = len(records)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/rx/identify-drug", methods=["POST"])
def rx_identify_drug():
    if not RX_ONLINE:
        return jsonify({"error":"Engine offline"}), 503
    body = request.get_json(force=True, silent=True) or {}
    name = body.get("name","").strip()
    if not name:
        return jsonify({"error":"Missing name field"}), 400
    return jsonify(identify_drug(name))


@app.route("/rx/interpret-lab", methods=["POST"])
def rx_interpret_lab():
    if not RX_ONLINE:
        return jsonify({"error":"Engine offline"}), 503
    body = request.get_json(force=True, silent=True) or {}
    return jsonify(interpret_lab_value(
        test   = body.get("test",""),
        value  = body.get("value",""),
        unit   = body.get("unit",""),
        gender = body.get("gender","male")
    ))


@app.route("/rx/extract-text", methods=["POST"])
def rx_extract_text():
    if not RX_ONLINE:
        return jsonify({"error":"Engine offline"}), 503
    body = request.get_json(force=True, silent=True) or {}
    text = body.get("text","").strip()
    if not text or len(text) < 10:
        return jsonify({"error":"Text too short"}), 400
    meds = extract_medicines_from_text(text)
    return jsonify({"medicines": meds, "count": len(meds)})


@app.route("/rx/status", methods=["GET"])
def rx_status():
    if not RX_ONLINE:
        return jsonify({"status":"offline"})
    return jsonify(get_engine_status())


if __name__ == "__main__":
    app.run(debug=False, port=5000, host="0.0.0.0")
