"""
HealthAI — Complete Flask Backend
"""
import os
import sys
import io

# --- FIX: Windows Emoji Crash (UnicodeEncodeError) ---
# Prevent `print("✅")` in xray_predict from crashing the entire engine.
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding and sys.stderr.encoding.lower() != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# --- FIX: Torch DLL Error (WinError 1114) ---
# Some Windows environments fail to find c10.dll. We explicitly add it to the search path.
try:
    import torch
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.exists(torch_lib):
        os.add_dll_directory(torch_lib)
except Exception as e:
    print(f"[DEBUG] Torch DLL helper skipped: {e}")

from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

app = Flask(__name__)
CORS(app)

ALLOWED = {"image/jpeg", "image/png", "image/webp"}
MAX_MB = 5 * 1024 * 1024

# --- Imports with partial failure protection ---
try:
    from healthai_predict import predict, health_check as text_hc
    TEXT_ONLINE = True
except Exception as e:
    TEXT_ONLINE = False
    print(f"[WARN] Text model failed: {e}")

try:
    from cross_questions_engine import get_cross_questions, refine_with_answers
    CROSSCHECK_ONLINE = True
except Exception as e:
    CROSSCHECK_ONLINE = False
    print(f"[WARN] Crosscheck engine failed: {e}")

try:
    from xray_predict import predict_xray, xray_status
    XRAY_ONLINE = True
except Exception as e:
    XRAY_ONLINE = False
    print(f"[WARN] X-ray predictor failed: {e}")


def validate_image(file_storage):
    if file_storage.content_type not in ALLOWED:
        raise ValueError("Invalid image type. Only JPEG, PNG, WEBP allowed.")
    img_bytes = file_storage.read()
    if len(img_bytes) > MAX_MB:
        raise ValueError("Image exceeds maximum 5MB size.")
    return img_bytes, file_storage.content_type


# 1. GET /health
@app.route("/health", methods=["GET"])
def health():
    res = {
        "status": "online",
        "version": "v7",
        "text_model": "online" if TEXT_ONLINE else "offline",
        "xray_model": "online" if XRAY_ONLINE else "offline",
        "crosscheck": "online" if CROSSCHECK_ONLINE else "offline",
    }
    if TEXT_ONLINE:
        hc_res = text_hc()
        res["diseases"] = hc_res.get("diseases", 0)
    if XRAY_ONLINE:
        xray_stat = xray_status()
        res["xray_mode"] = xray_stat.get("mode", "unknown")
        res["xray_accuracy"] = xray_stat.get("estimated_accuracy", "unknown")
    return jsonify(res)


# 2. POST /predict
@app.route("/predict", methods=["POST"])
def predict_endpoint():
    if not TEXT_ONLINE:
        return jsonify({"error": "Text AI engine is offline."}), 503
    
    data = request.get_json(silent=True) or {}
    symptoms = data.get("symptoms", "").strip()
    if not symptoms:
        return jsonify({"error": "No symptoms provided."}), 400
    
    return jsonify(predict(symptoms))


# 3. POST /predict/with-crosscheck
@app.route("/predict/with-crosscheck", methods=["POST"])
def predict_with_crosscheck():
    if not TEXT_ONLINE:
        return jsonify({"error": "Text AI engine is offline."}), 503
    if not CROSSCHECK_ONLINE:
        return jsonify({"error": "Cross-check engine is offline."}), 503
    
    data = request.get_json(silent=True) or {}
    symptoms = data.get("symptoms", "").strip()
    if not symptoms:
        return jsonify({"error": "No symptoms provided."}), 400
    
    result = predict(symptoms)
    top3 = result.get("top3", [])
    result["cross_check"] = get_cross_questions(top3, 0.50)
    result["original_symptoms"] = symptoms
    return jsonify(result)


# 4. POST /predict/refine
@app.route("/predict/refine", methods=["POST"])
def predict_refine():
    if not CROSSCHECK_ONLINE:
        return jsonify({"error": "Cross-check engine is offline."}), 503
    
    data = request.get_json(silent=True) or {}
    original_symptoms = data.get("original_symptoms", "")
    answers = data.get("answers", {})
    top3 = data.get("top3", [])
    
    if not original_symptoms or not top3:
        return jsonify({"error": "Missing original_symptoms or top3."}), 400
    
    return jsonify(refine_with_answers(top3, answers, original_symptoms))


# 5. POST /predict/xray
@app.route("/predict/xray", methods=["POST"])
def predict_xray_endpoint():
    if not XRAY_ONLINE:
        return jsonify({"error": "X-ray AI engine is offline."}), 503
    
    if "image" not in request.files:
        return jsonify({"error": "No 'image' file provided."}), 400
    
    file = request.files["image"]
    try:
        img_bytes, mime_type = validate_image(file)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
        
    symptoms = request.form.get("symptoms", "").strip()
    lab = request.form.get("lab", "").strip()
    
    xr = predict_xray(img_bytes, mime_type, symptoms, lab)
    
    if TEXT_ONLINE and (symptoms or lab):
        combined_text = (symptoms + " " + lab).strip()
        xr["text_prediction"] = predict(combined_text)
        
    return jsonify(xr)


# 6. POST /predict/image (MAIN SMART ENDPOINT)
@app.route("/predict/image", methods=["POST"])
def predict_image_combo():
    has_image = "image" in request.files
    symptoms = request.form.get("symptoms", "").strip()
    lab = request.form.get("lab", "").strip()
    has_text = bool(symptoms or lab)
    
    if has_image:
        if not XRAY_ONLINE:
            return jsonify({"error": "X-ray AI engine is offline."}), 503
            
        file = request.files["image"]
        try:
            img_bytes, mime_type = validate_image(file)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
            
        xray_res = predict_xray(img_bytes, mime_type, symptoms, lab)
        
        text_res = None
        
        mode = "image_only"
        if has_text and TEXT_ONLINE:
            mode = "image+text"
            text_res = predict((symptoms + " " + lab).strip())
            
        # Top predictions extraction from X-Ray res
        top_disease = xray_res.get("likely_disease", "")
        top_display = xray_res.get("disease_display", "")
        top_confidence = xray_res.get("confidence_score", 0.0)
        category = xray_res.get("category", "")
        
        # Build summary
        combined_summary = ""
        if text_res and top_disease:
            t_disease = text_res.get("disease", "")
            t_display = text_res.get("display", "")
            
            x_disease_first = top_disease.lower().split('_')[0]
            t_disease_first = t_disease.lower().split('_')[0]
            
            if x_disease_first == t_disease_first:
                combined_summary = f"Both X-ray and symptom analysis agree: {top_display}. High confidence."
            else:
                combined_summary = f"X-ray suggests {top_display}, symptoms suggest {t_display}. See a doctor."
        else:
            combined_summary = "Image analysis highly recommends clinical review based on findings."
            
        return jsonify({
            "mode": mode,
            "image_analysis": xray_res,
            "text_prediction": text_res,
            "top_disease": top_disease,
            "top_display": top_display,
            "top_confidence": top_confidence,
            "category": category,
            "combined_summary": combined_summary
        })
        
    elif has_text:
        if not TEXT_ONLINE:
            return jsonify({"error": "Text AI engine is offline."}), 503
            
        combined = (symptoms + " " + lab).strip()
        result = predict(combined)
        if CROSSCHECK_ONLINE:
            result["cross_check"] = get_cross_questions(result.get("top3", []), 0.50)
        else:
            result["cross_check"] = {}
        result["original_symptoms"] = combined
        result["mode"] = "text_only"
        return jsonify(result)
        
    else:
        return jsonify({"error": "No input provided"}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
