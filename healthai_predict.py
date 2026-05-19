"""
HealthAI Prediction Engine v6
================================
Drop-in replacement for all previous predict versions.
Loads: checkpoints/healthai_model_v6.pkl
       checkpoints/label_encoder.pkl
       profiler/tfidf_profiler_dict.pkl
"""

import os, warnings
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

BASE     = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(BASE, "checkpoints")
PROF_DIR = os.path.join(BASE, "profiler")

# ── Singleton loader ──────────────────────────────────────────────────────────
_model    = None
_encoder  = None
_profiler = None

def _load():
    global _model, _encoder, _profiler
    if _model is None:
        _model    = joblib.load(os.path.join(CKPT_DIR, "healthai_model_v6.pkl"))
        _encoder  = joblib.load(os.path.join(CKPT_DIR, "label_encoder.pkl"))
        _profiler = joblib.load(os.path.join(PROF_DIR,  "tfidf_profiler_dict.pkl"))
    return _model, _encoder, _profiler

# ── Core prediction ───────────────────────────────────────────────────────────
def predict(symptom_text: str) -> dict:
    """
    Returns:
        {
          "disease"   : "dengue",
          "display"   : "Dengue Fever",
          "category"  : "vector_borne",
          "confidence": 0.9742,
          "top3"      : [
              {"disease":"dengue","display":"Dengue Fever","category":"vector_borne","confidence":0.9742},
              {"disease":"malaria","display":"Malaria","category":"vector_borne","confidence":0.0178},
              {"disease":"chikungunya","display":"Chikungunya","category":"vector_borne","confidence":0.0040},
          ]
        }
    """
    if not symptom_text or len(symptom_text.strip()) < 3:
        return {"error": "Please enter at least a few symptoms."}

    model, le, profiler = _load()

    # Primary prediction (model)
    proba  = model.predict_proba([symptom_text])[0]
    classes = model.classes_   # same order as proba
    top_idx = np.argsort(proba)[::-1][:3]

    category_map  = profiler["category_map"]
    display_names = profiler["display_names"]

    top3 = []
    for idx in top_idx:
        cls = classes[idx]
        top3.append({
            "disease"    : cls,
            "display"    : display_names.get(cls, cls.replace("_"," ").title()),
            "category"   : category_map.get(cls, "unknown"),
            "confidence" : round(float(proba[idx]), 4),
        })

    best = top3[0]
    return {
        "disease"   : best["disease"],
        "display"   : best["display"],
        "category"  : best["category"],
        "confidence": best["confidence"],
        "top3"      : top3,
    }


def predict_category(symptom_text: str) -> dict:
    """
    Returns the disease category prediction only (neurological / vector_borne / respiratory).
    Uses cosine similarity against category-level centroids.
    """
    model, le, profiler = _load()
    feat_layer = model.named_steps["feat"]
    centroids  = profiler["centroids"]
    cat_map    = profiler["category_map"]

    vec = feat_layer.transform([symptom_text])

    # Aggregate scores per category
    cat_scores = {}
    for cls, centroid in centroids.items():
        cat = cat_map.get(cls, "unknown")
        sim = float(cosine_similarity(vec, centroid.reshape(1,-1))[0][0])
        cat_scores[cat] = cat_scores.get(cat, 0.0) + sim

    total = sum(cat_scores.values()) or 1.0
    cat_conf = {k: round(v/total, 4) for k, v in cat_scores.items()}
    best_cat  = max(cat_conf, key=cat_conf.get)

    return {"category": best_cat, "scores": cat_conf}


def health_check() -> dict:
    try:
        model, le, profiler = _load()
        test = predict("fever headache joint pain")
        return {
            "status"   : "online",
            "version"  : "v6",
            "diseases" : len(le.classes_),
            "classes"  : list(le.classes_),
            "test_pred": test["disease"],
        }
    except Exception as e:
        return {"status": "offline", "error": str(e)}


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n=== HealthAI Prediction Engine v6 ===\n")

    hc = health_check()
    print(f"Status  : {hc['status']}")
    print(f"Version : {hc.get('version','?')}")
    print(f"Classes : {hc.get('diseases','?')}")
    print()

    test_cases = [
        ("NS1 antigen positive platelet 42000 thrombocytopenia retro-orbital pain tourniquet test positive",
         "DENGUE"),
        ("seizures EEG spike wave levetiracetam AED subtherapeutic anticonvulsant",
         "EPILEPSY"),
        ("sudden weakness aphasia CT haemorrhage MRI DWI infarct FAST positive",
         "STROKE"),
        ("smear positive plasmodium falciparum RDT positive chills rigors splenomegaly",
         "MALARIA"),
        ("eschar black necrotic ulcer weil felix positive scrub typhus high fever hepatitis",
         "SCRUB TYPHUS"),
        ("progressive dyspnoea barrel chest COPD smoker 40 pack years FEV1 FVC ratio obstructive",
         "COPD"),
        ("wheeze nocturnal cough PFT reversibility positive salbutamol bronchospasm IgE elevated",
         "ASTHMA"),
        ("AFB smear positive sputum CBNAAT MTB detected night sweats weight loss",
         "TUBERCULOSIS"),
        ("right lower lobe consolidation Strep pneumoniae fever pleuritic chest pain",
         "PNEUMONIA"),
        ("progressive memory loss MRI hippocampal atrophy dementia Alzheimer",
         "DEMENTIA"),
        ("cogwheel rigidity micrographia resting tremor lewy body Parkinson",
         "PARKINSON'S"),
        ("joint swelling bilateral finger joint pain epidemic area IgM chikungunya positive",
         "CHIKUNGUNYA"),
    ]

    all_correct = True
    for symptoms, expected in test_cases:
        result = predict(symptoms)
        correct = expected.lower().replace("'","") in result["disease"].replace("_"," ")
        status  = "✅" if correct else "❌"
        if not correct: all_correct = False
        print(f"{status} Expected: {expected:<22} Got: {result['display']:<30} ({result['confidence']*100:.1f}%)")

    print(f"\n{'🎯 ALL PREDICTIONS CORRECT' if all_correct else '⚠️ Some incorrect'}\n")
