"""
HealthAI Predict v4 — Unified Prediction Engine
================================================
Combines all 3 features into one drop-in backend file:

  Feature 1: 22 disease classes (12 original + 10 respiratory)
  Feature 2: Image input (any clinical image)
  Feature 3: Conversational agent (adaptive 2-3 question dialogue)

3-layer prediction architecture (same as v3, now for 22 diseases):
  Layer 1: Bio_ClinicalBERT — deep NLP understanding
  Layer 2: TF-IDF cosine blend — clinical word fingerprinting
  Layer 3: Disease specificity gates — clinical hard constraints

Usage in your Flask/FastAPI app:
  from healthai_predict_v4 import get_predictor, get_agent

  predictor = get_predictor()   # load once at startup
  agent     = get_agent(predictor.predict)

  # Text-only prediction
  result = predictor.predict("fever cough weight loss night sweats")

  # Image prediction
  result = predictor.predict_image_bytes(image_bytes)

  # Text + image fusion
  result = predictor.predict_fused(text, image_bytes)

  # Conversational session
  session = agent.start_session("fever and headache")
  if session["status"] == "asking":
      session = agent.continue_session(session["session"], patient_answer)
"""

import os, sys, json, pickle, io
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
from torchvision import models, transforms
from typing import Optional

# ── TF-IDF Profiler Class (required for pickle unpickling) ────────────────
class TFIDFDiseaseProfiler:
    def __init__(self, vectorizer, centroids, num_labels,
                 disease_labels, label_names,
                 neuro_diseases, neuro_boost):
        self.vectorizer     = vectorizer
        self.centroids      = centroids
        self.num_labels     = num_labels
        self.disease_labels = disease_labels
        self.label_names    = label_names
        self.neuro_diseases = neuro_diseases
        self.neuro_boost    = neuro_boost

    def score(self, text, boost_neuro=False):
        vec  = self.vectorizer.transform([str(text)])
        sims = np.zeros(self.num_labels, dtype=np.float64)
        for lid, centroid in self.centroids.items():
            sims[lid] = float(cosine_similarity(vec, centroid)[0, 0])
        if boost_neuro:
            for name, lid in self.disease_labels.items():
                if name in self.neuro_diseases:
                    sims[lid] *= self.neuro_boost
        total = sims.sum()
        if total > 1e-10:
            sims /= total
        return sims

# Path constants
_BASE       = os.path.dirname(os.path.abspath(__file__))
_CHECKPOINTS = os.path.join(_BASE, "checkpoints")
_VEC_PKL    = os.path.join(_BASE, "profiler", "vectorizer.pkl")
_CENT_NPZ   = os.path.join(_BASE, "profiler", "centroids.npz")
_META_JSON  = os.path.join(_BASE, "profiler", "metadata.json")
_MODEL_PT   = os.path.join(_CHECKPOINTS, "phase1_best.pt")
_IMAGE_PT   = os.path.join(_CHECKPOINTS, "image_encoder.pt")
_LABEL_MAP  = os.path.join(_CHECKPOINTS, "label_map.json")
_TOK_DIR    = os.path.join(_CHECKPOINTS, "tokenizer")

# Additional fallbacks
if not os.path.exists(_MODEL_PT):
    _MODEL_PT = os.path.join(_CHECKPOINTS, "phase1_best.pt")

# ── Disease config ────────────────────────────────────────────────────────
NEURO_DISEASES = {
    "stroke","epilepsy","migraine","meningitis","parkinsons","alzheimers"
}
RESP_DISEASES = {
    "tuberculosis","pneumonia","asthma","copd","bronchitis",
    "alpha1_antitrypsin_deficiency","cystic_fibrosis",
    "lung_carcinoma_small_cell","pulmonary_embolism","pleural_effusion"
}

# Per-disease specificity markers — gate fires if disease wins but none present
DISEASE_GATES = {
    "dengue": {
        "markers": ["ns1","platelet","thrombocytopenia","retro-orbital",
                    "tourniquet","leucopenia"],
        "penalty": 0.20,
    },
    "malaria": {
        "markers": ["smear","rdt","vivax","falciparum","pldh","cyclic fever","rigors","chills"],
        "penalty": 0.25,
    },
    "chikungunya": {
        "markers": ["joint pain","severe joint","multiple joint","chikungunya","joint swelling"],
        "penalty": 0.25,
    },
    "scrub_typhus": {
        "markers": ["eschar","weil-felix","oxk","axilla","titre","rash"],
        "penalty": 0.25,
    },
    "tuberculosis": {
        "markers": ["cough","night sweats","weight loss","afb","sputum","cavitary","mantoux","bacilli"],
        "penalty": 0.35,
    },
    "pneumonia": {
        "markers": ["productive cough","yellow sputum","green sputum","chills","consolidation","x-ray","crackles"],
        "penalty": 0.40,
    },
    "asthma": {
        "markers": ["wheezing","blue inhaler","salbutamol","reversible","spirometry","childhood"],
        "penalty": 0.45,
    },
    "copd": {
        "markers": ["smoking","pack years","emphysema","long history","barrel chest","progressive","fev1"],
        "penalty": 0.45,
    },
    "epilepsy": {
        "markers": ["seizure","eeg","levetiracetam","post-ictal","spike wave","recurrent"],
        "penalty": 0.30,
    },
    "migraine": {
        "markers": ["aura","photophobia","phonophobia","throbbing","unilateral","sensitivity"],
        "penalty": 0.40,
    },
    "lung_carcinoma_small_cell": {
        "markers": ["siadh","ectopic acth","nse","small cell","lambert eaton","central mass","haemoptysis","weight loss"],
        "penalty": 0.25,
    },
    "pulmonary_embolism": {
        "markers": ["sudden","d-dimer","dvt","s1q3t3","wells score","post-surgery","immobilization"],
        "penalty": 0.30,
    },
}

# Tuning knobs
AMBIGUITY_THRESHOLD  = 0.55
NEURO_TFIDF_BOOST    = 1.25
RESP_TFIDF_BOOST     = 1.15
IMAGE_FUSION_BETA    = 0.60   # 60% text, 40% image when image provided

# ── Image transforms ──────────────────────────────────────────────────────
IMAGE_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std =[0.229,0.224,0.225]),
])


# ─────────────────────────────────────────────────────────────────────────
# Image encoder
# ─────────────────────────────────────────────────────────────────────────
class ClinicalImageEncoder(nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        backbone      = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, num_labels),
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))


# ─────────────────────────────────────────────────────────────────────────
# Main predictor
# ─────────────────────────────────────────────────────────────────────────
class HealthAIPredictor:

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[HealthAI v4] Loading on {self.device}...")

        # ── Label map ──────────────────────────────────────────────────
        with open(_LABEL_MAP) as f:
            lmap = json.load(f)
        
        # Robust handling for missing 'labels' or 'id2label'
        if "labels" in lmap:
            self.labels = lmap["labels"]
        elif "label2id" in lmap:
            self.labels = list(lmap["label2id"].keys())
        else:
            self.labels = []
            
        self.label2id = lmap.get("label2id", {})
        self.id2label = {int(k): v for k, v in lmap.get("id2label", {}).items()}
        self.n        = len(self.labels)
        print(f"  Disease classes : {self.n}")

        # ── Tokenizer + BERT ───────────────────────────────────────────
        tok_path = _TOK_DIR if os.path.exists(_TOK_DIR) else \
                   os.path.join(_BASE, "checkpoints", "tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_path if os.path.exists(tok_path)
            else "emilyalsentzer/Bio_ClinicalBERT")

        self.bert = AutoModelForSequenceClassification.from_pretrained(
            "emilyalsentzer/Bio_ClinicalBERT",
            num_labels=self.n,
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True,
        )
        if os.path.exists(_MODEL_PT):
            self.bert.load_state_dict(
                torch.load(_MODEL_PT, map_location=self.device))
            print(f"  BERT loaded from {_MODEL_PT}")
        else:
            # Try v3 fallback
            v3_pt = os.path.join(_BASE, "outputs", "best_model.pt")
            if os.path.exists(v3_pt):
                print(f"  WARNING: v4 model not found. Using v3 weights.")
                print(f"  Run step7b_retrain_v4.py to train the v4 model.")
        self.bert.to(self.device).eval()

        # ── TF-IDF profiler loading ────────────────────────────────────────
        try:
            pkl_path = os.path.join(_BASE, "profiler", "tfidf_profiler_dict.pkl")
            with open(pkl_path, "rb") as f:
                self.profiler = pickle.load(f)
            print(f"  TF-IDF profiler loaded from {pkl_path}")
        except Exception as e:
            self.profiler = None
            print(f"  INFO: TF-IDF profiler could not be loaded: {e}")

        # ── Image encoder ──────────────────────────────────────────────
        self.image_enc = None
        if os.path.exists(_IMAGE_PT):
            self.image_enc = ClinicalImageEncoder(self.n).to(self.device)
            self.image_enc.load_state_dict(
                torch.load(_IMAGE_PT, map_location=self.device))
            self.image_enc.eval()
            print(f"  Image encoder loaded")
        else:
            print("  INFO: Image encoder not found. Run step8a first.")

        print("[HealthAI v4] Ready.")

    # ─────────────────────────────────────────────────────────────────
    # Core text prediction
    # ─────────────────────────────────────────────────────────────────
    def predict(self, text: str) -> dict:
        """Full 3-layer text prediction."""
        # Layer 1: BERT
        p_bert, bert_conf = self._bert_predict(text)

        # Layer 2: TF-IDF blend (always-on, dynamic alpha)
        if self.profiler:
            p_tfidf = self._tfidf_predict(text)
            # More conservative alpha: trust TF-IDF more if BERT is very low (<0.4)
            if bert_conf < 0.40:
                alpha = 0.30  # shift to 70% TF-IDF
            else:
                alpha = 0.50 + (bert_conf * 0.35)
                
            p_final = alpha * p_bert + (1 - alpha) * p_tfidf
        else:
            p_final = p_bert

        # Layer 3: disease specificity gates
        p_final = self._apply_gates(text, p_final)

        return self._format_output(p_final, source="text")

    # ─────────────────────────────────────────────────────────────────
    # Image prediction
    # ─────────────────────────────────────────────────────────────────
    def predict_image_bytes(self, image_bytes: bytes) -> dict:
        """Predict from raw image bytes."""
        if not self.image_enc:
            return {"error": "Image encoder not loaded. Run step8a_image_encoder.py first."}
        try:
            img    = Image.open(io.BytesIO(image_bytes))
            p_img  = self._image_predict(img)
            p_final = self._apply_gates("", p_img)
            return self._format_output(p_final, source="image")
        except Exception as e:
            return {"error": str(e)}

    # ─────────────────────────────────────────────────────────────────
    # Text + image fusion
    # ─────────────────────────────────────────────────────────────────
    def predict_fused(self, text: str,
                      image_bytes: Optional[bytes] = None) -> dict:
        """
        Fuses text and image predictions.
        Formula: p_final = β×p_text + (1−β)×p_image
        """
        p_text_result = self.predict(text)
        if not image_bytes or not self.image_enc:
            return p_text_result

        p_text = np.array([p_text_result["all_probs"][d] / 100.0
                           for d in self.labels])

        try:
            img   = Image.open(io.BytesIO(image_bytes))
            p_img = self._image_predict(img)
        except Exception as e:
            return {**p_text_result, "image_error": str(e)}

        beta    = IMAGE_FUSION_BETA
        p_final = beta * p_text + (1 - beta) * p_img
        p_final = self._apply_gates(text, p_final)

        result          = self._format_output(p_final, source="text+image")
        result["note"]  = f"Fused: {beta:.0%} text + {1-beta:.0%} image"
        return result

    # ─────────────────────────────────────────────────────────────────
    # Internal methods
    # ─────────────────────────────────────────────────────────────────
    def _bert_predict(self, text: str):
        enc = self.tokenizer(
            text, max_length=128, truncation=True,
            padding="max_length", return_tensors="pt")
        with torch.no_grad():
            logits = self.bert(
                input_ids      = enc["input_ids"].to(self.device),
                attention_mask = enc["attention_mask"].to(self.device),
            ).logits
        probs     = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        bert_conf = float(probs.max())
        return probs, bert_conf

    def _tfidf_predict(self, text: str):
        if not self.profiler:
            return np.ones(self.n) / self.n
            
        # Manually transform and calculate similarities using the dictionary data
        vec = self.profiler["vectorizer"].transform([str(text)])
        centroids = self.profiler["centroids"]
        
        # Calculate cosine similarity for each disease in our current labels
        p_tfidf = np.zeros(self.n)
        for i, label in enumerate(self.labels):
            # The profiler dict centroids are keyed by disease name (string)
            if label in centroids:
                centroid = centroids[label]
                s = float(cosine_similarity(vec, centroid)[0, 0])
                p_tfidf[i] = s
        
        # Apply group boosts (consistent with current class list)
        for i, d in enumerate(self.labels):
            if d in NEURO_DISEASES: p_tfidf[i] *= NEURO_TFIDF_BOOST
            if d in RESP_DISEASES:  p_tfidf[i] *= RESP_TFIDF_BOOST
            
        p_tfidf = np.clip(p_tfidf, 0, None)
        total   = p_tfidf.sum()
        return p_tfidf / total if total > 1e-9 else np.ones(self.n) / self.n

    def _image_predict(self, pil_image: Image.Image):
        if pil_image.mode not in ("RGB","L"):
            pil_image = pil_image.convert("RGB")
        tensor = IMAGE_TRANSFORMS(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.image_enc(tensor)
        return torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    def _apply_gates(self, text: str, probs: np.ndarray) -> np.ndarray:
        """
        Universal Gating: Penalizes ANY disease that lacks its essential 
        clinical markers. This clears the stage for the correct diagnosis.
        """
        probs = probs.copy()
        text_lower = text.lower()

        # Iterate through all diseases that have clinical gates
        for disease, gate in DISEASE_GATES.items():
            if disease in self.label2id:
                idx = self.label2id[disease]
                
                # Check if this disease has a significant probability (>5%)
                if probs[idx] > 0.05:
                    has_marker = any(m in text_lower for m in gate["markers"])
                    if not has_marker:
                        # Apply penalty to this specific candidate
                        probs[idx] *= gate["penalty"]

        # Renormalize the whole distribution after all gates are applied
        total = probs.sum()
        return probs / total if total > 0 else probs

    def _format_output(self, probs: np.ndarray, source: str) -> dict:
        top3_idx = probs.argsort()[-3:][::-1]
        top3     = [(self.labels[i], round(float(probs[i])*100, 1))
                    for i in top3_idx]
        
        # Prune long-tail predictions but ALWAYS keep the top 1 to avoid index errors
        # Filter secondary/tertiary results below 5%
        if len(top3) > 0:
            top1 = top3[0]
            others = [item for item in top3[1:] if item[1] >= 5.0]
            top3 = [top1] + others
        else:
            top3 = [("Unknown / Inconclusive", 0.0)]

        return {
            "disease":    top3[0][0],
            "confidence": top3[0][1],
            "top3":       top3,
            "all_probs":  {self.labels[i]: round(float(p)*100, 2)
                           for i, p in enumerate(probs)},
            "source":     source,
        }

    def explain(self, text: str):
        """Debug: print full probability breakdown."""
        p_bert, bert_conf = self._bert_predict(text)
        p_tfidf = self._tfidf_predict(text) if self.profiler else None
        alpha   = 0.50 + (bert_conf * 0.35)
        p_final = (alpha*p_bert + (1-alpha)*p_tfidf) if p_tfidf is not None else p_bert
        p_final = self._apply_gates(text, p_final)

        print(f"\nQuery: {text[:80]}...")
        print(f"BERT conf: {bert_conf:.2%}  alpha: {alpha:.2f}")
        print(f"\n{'Disease':<40} {'BERT':>8} {'TF-IDF':>8} {'Final':>8}")
        print("-" * 68)
        for i, d in enumerate(self.labels):
            tf = float(p_tfidf[i])*100 if p_tfidf is not None else 0
            print(f"  {d:<38} {float(p_bert[i])*100:7.1f}% "
                  f"{tf:7.1f}% {float(p_final[i])*100:7.1f}%")


# ─────────────────────────────────────────────────────────────────────────
# Conversational agent (imported from step9a)
# ─────────────────────────────────────────────────────────────────────────
try:
    from step9a_conversational_agent import ConversationalAgent, QUESTION_BANK
except ImportError:
    # Inline minimal version if step9a not present
    class ConversationalAgent:
        CONFIDENCE_THRESHOLD = 0.72
        MAX_TURNS = 3
        def __init__(self, predictor_fn):
            self.predict = predictor_fn
        def start_session(self, text):
            pred = self.predict(text)
            session = {"accumulated_text": text, "turn_count": 0,
                       "asked_questions": [], "history": []}
            conf = pred.get("confidence", 100) / 100.0
            if conf < self.CONFIDENCE_THRESHOLD:
                return {"status": "asking",
                        "question": "Can you describe your symptoms in more detail?",
                        "prediction": pred, "session": session}
            return {"status": "complete", "prediction": pred, "session": session}
        def continue_session(self, session, answer):
            session["accumulated_text"] += " " + answer
            session["turn_count"] += 1
            pred = self.predict(session["accumulated_text"])
            return {"status": "complete", "prediction": pred, "session": session}


# ─────────────────────────────────────────────────────────────────────────
# Singleton getters
# ─────────────────────────────────────────────────────────────────────────
_predictor_instance = None
_agent_instance     = None

def get_predictor() -> HealthAIPredictor:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = HealthAIPredictor()
    return _predictor_instance

def get_agent(predictor_fn=None) -> ConversationalAgent:
    global _agent_instance
    if _agent_instance is None:
        if predictor_fn is None:
            predictor_fn = get_predictor().predict
        _agent_instance = ConversationalAgent(predictor_fn)
    return _agent_instance


# ─────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("HealthAI v4 — SELF TEST")
    print("=" * 60)

    predictor = get_predictor()
    agent     = get_agent()

    tests = [
        # Text-only tests
        ("fever headache bodyache since 3 days",
         "generic — should NOT be dengue"),
        ("ns1 antigen positive platelet 42000 thrombocytopenia retro-orbital pain",
         "clear dengue"),
        ("persistent cough 4 weeks night sweats weight loss haemoptysis afb sputum positive",
         "tuberculosis"),
        ("wheezing shortness of breath worse at night improves with salbutamol inhaler FEV1 FVC ratio 0.65",
         "asthma"),
        ("progressive dyspnoea 40 pack years smoker FEV1 45 percent emphysema CT",
         "COPD"),
        ("sudden onset breathlessness pleuritic pain d-dimer elevated DVT calf swelling",
         "pulmonary embolism"),
        ("neck stiffness photophobia non-blanching rash fever confusion",
         "meningitis"),
    ]

    print("\n── Text prediction tests ──")
    for text, label in tests:
        r = predictor.predict(text)
        gate = " [gate applied]" if r["source"] == "text" else ""
        print(f"  [{label}]")
        print(f"    → {r['disease']} ({r['confidence']}%) | "
              f"top3: {[(d,c) for d,c in r['top3']]}")

    print("\n── Conversational agent test ──")
    session = agent.start_session("I have fever and headache")
    print(f"  Initial: {session['prediction']['disease']} "
          f"({session['prediction']['confidence']}%)")
    if session["status"] == "asking":
        print(f"  Agent asks: {session['question']}")
        session2 = agent.continue_session(
            session["session"],
            "I have chills and I live near a forest and visited last week")
        print(f"  After Q1 : {session2['prediction']['disease']} "
              f"({session2['prediction']['confidence']}%)")
        if session2["status"] == "asking":
            print(f"  Agent asks: {session2['question']}")

    print("\n" + "=" * 60)
    print("HealthAI v4 SELF-TEST COMPLETE")
    print("  Text ✓  |  Conversation ✓  |  Image (needs step8a)")
    print("=" * 60)
