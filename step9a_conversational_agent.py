"""
STEP 9a — Conversational Agent (2-Face Dialogue)
=================================================
Implements the adaptive question-asking agent.

How it works:
  Turn 1: Patient provides initial symptoms
          → Model makes a first prediction
          → If confidence < threshold, agent selects
            the most discriminating follow-up question
            from a disease-specific question bank

  Turn 2: Patient answers follow-up question
          → Answer is appended to symptom text
          → Model re-scores with enriched context
          → If still uncertain, one more question

  Turn 3: (optional) Final clarifying question
          → Final prediction returned

The agent selects questions based on which diseases
are in the current top-3 differential — it asks the
question most likely to separate them.

Run: python step9a_conversational_agent.py
"""

import os, sys, json, pickle
import numpy as np
from typing import Optional

# ── Question bank ─────────────────────────────────────────────────────────
# Structure: disease → list of (question, follow_up_keywords)
# keywords are added to the symptom text if the patient answers yes

QUESTION_BANK = {

    # ── Vector-borne ──────────────────────────────────────────────────────
    "dengue": [
        ("Do you have pain behind your eyes (retro-orbital pain)?",
         "retro-orbital pain"),
        ("Has your platelet count been checked? Is it low?",
         "thrombocytopenia platelet low"),
        ("Do you have a skin rash with small red spots?",
         "petechial rash dengue"),
    ],
    "malaria": [
        ("Do you have chills and shaking before the fever?",
         "chills rigors cyclical fever"),
        ("Have you recently travelled to or live in a forested or rural area?",
         "forest area malaria exposure travel"),
        ("Has a blood smear or rapid malaria test been done?",
         "blood smear rdt malaria positive"),
    ],
    "scrub_typhus": [
        ("Do you have a small painless black scab (eschar) anywhere on your body?",
         "eschar scrub typhus tache noire"),
        ("Have you been in scrubland, fields, or forests recently?",
         "scrubland exposure mite bite"),
        ("Do you have swollen lymph nodes near the eschar?",
         "lymphadenopathy regional scrub typhus"),
    ],
    "chikungunya": [
        ("Are your joints severely swollen and painful, especially wrists and ankles?",
         "polyarthritis joint swelling chikungunya"),
        ("Did the joint pain start very suddenly with the fever?",
         "sudden joint pain bilateral symmetric chikungunya"),
    ],
    "leptospirosis": [
        ("Have you been wading in floodwater or come into contact with animal urine?",
         "flood water exposure leptospirosis animal urine"),
        ("Do you have yellowing of the eyes (jaundice)?",
         "jaundice icterus leptospirosis weil disease"),
        ("Do you have muscle pain especially in calves?",
         "calf muscle pain myalgia leptospirosis"),
    ],
    "japanese_encephalitis": [
        ("Have you been in a rural rice-growing or pig-farming area?",
         "rice field pig farm japanese encephalitis vector area"),
        ("Are you confused, having seizures, or very drowsy?",
         "encephalitis altered consciousness seizures"),
    ],

    # ── Neurological ─────────────────────────────────────────────────────
    "stroke": [
        ("Did the weakness or speech problem start suddenly, within seconds or minutes?",
         "sudden onset weakness facial droop aphasia stroke"),
        ("Is there weakness or numbness on only one side of your body?",
         "unilateral weakness hemiplegia stroke"),
        ("Do you have FAST symptoms: Face drooping, Arm weakness, Speech difficulty?",
         "facial asymmetry arm drift speech slurred stroke"),
    ],
    "epilepsy": [
        ("Have you had episodes of shaking or jerking movements you couldn't control?",
         "tonic clonic seizure convulsion epilepsy"),
        ("Do you sometimes lose consciousness or have blank spells?",
         "absence seizure loss of consciousness epilepsy"),
        ("Have you bitten your tongue or been incontinent during an episode?",
         "tongue bite incontinence post-ictal epilepsy"),
    ],
    "migraine": [
        ("Is the headache on only one side and throbbing?",
         "unilateral throbbing headache migraine"),
        ("Does light or sound make the headache worse?",
         "photophobia phonophobia migraine"),
        ("Do you have nausea or vomiting with the headache?",
         "nausea vomiting migraine"),
        ("Do you get visual disturbances (aura) before the headache?",
         "visual aura scintillating scotoma migraine"),
    ],
    "meningitis": [
        ("Is your neck stiff — can you touch your chin to your chest?",
         "neck stiffness nuchal rigidity meningitis"),
        ("Do bright lights make the headache or eye pain much worse?",
         "photophobia meningeal irritation meningitis"),
        ("Do you have a non-blanching purple rash?",
         "petechial purpuric non-blanching rash meningococcal"),
    ],
    "parkinsons": [
        ("Do you have a tremor that is worse when your hand is resting?",
         "resting tremor pill rolling parkinsons"),
        ("Has your handwriting become smaller recently?",
         "micrographia bradykinesia parkinsons"),
        ("Do you walk with small shuffling steps?",
         "shuffling gait festination parkinsons"),
    ],
    "alzheimers": [
        ("Are you or your family noticing memory problems for recent events?",
         "short term memory loss alzheimers dementia"),
        ("Is there difficulty with familiar tasks like cooking or handling money?",
         "activities daily living impaired alzheimers"),
        ("Is the memory problem getting gradually worse over months or years?",
         "progressive cognitive decline alzheimers"),
    ],

    # ── Respiratory ──────────────────────────────────────────────────────
    "tuberculosis": [
        ("Have you been coughing for more than 3 weeks?",
         "prolonged cough three weeks tuberculosis"),
        ("Are you coughing up blood or blood-stained sputum?",
         "haemoptysis blood sputum tuberculosis"),
        ("Do you have night sweats and unexplained weight loss?",
         "night sweats weight loss tuberculosis"),
    ],
    "pneumonia": [
        ("Do you have a high fever with shaking chills and productive cough?",
         "fever chills productive cough pneumonia"),
        ("Is there sharp chest pain that gets worse when you breathe deeply?",
         "pleuritic chest pain pneumonia"),
        ("Has a chest X-ray been done showing a white patch or consolidation?",
         "consolidation chest x-ray pneumonia"),
    ],
    "asthma": [
        ("Do your breathing problems come and go, and improve with a blue inhaler?",
         "reversible wheeze salbutamol inhaler asthma"),
        ("Do symptoms worsen with exercise, cold air, or allergens like dust?",
         "exercise trigger allergen cold air asthma"),
        ("Do you wake up at night with cough or wheeze?",
         "nocturnal cough wheeze asthma"),
    ],
    "copd": [
        ("Do you have a long history of smoking — more than 10 pack years?",
         "heavy smoker pack years copd"),
        ("Is your breathlessness progressively getting worse over years?",
         "progressive exertional dyspnoea copd"),
        ("Have you had multiple chest infections requiring hospitalization?",
         "recurrent exacerbations copd hospitalization"),
    ],
    "bronchitis": [
        ("Has the cough been present for most of 3 months in each of the last 2 years?",
         "chronic productive cough 3 months bronchitis"),
        ("Is the sputum clear or slightly yellow without high fever?",
         "mucoid sputum no fever bronchitis"),
    ],
    "alpha1_antitrypsin_deficiency": [
        ("Did emphysema or breathing problems start before age 45?",
         "early onset emphysema young age alpha1 antitrypsin"),
        ("Is there a family history of emphysema or liver disease?",
         "family history emphysema liver disease alpha1"),
        ("Are you a non-smoker or only a light smoker with severe emphysema?",
         "non-smoker emphysema alpha1 antitrypsin deficiency"),
    ],
    "cystic_fibrosis": [
        ("Were you diagnosed with recurrent chest infections since childhood?",
         "childhood chest infections cystic fibrosis"),
        ("Do you have problems with digestion, fatty stools, or poor weight gain?",
         "malabsorption steatorrhoea pancreatic insufficiency cystic fibrosis"),
        ("Has a sweat chloride test been done?",
         "sweat chloride test positive cystic fibrosis"),
    ],
    "lung_carcinoma_small_cell": [
        ("Have you had a significant unintentional weight loss recently?",
         "weight loss malignancy lung carcinoma"),
        ("Is there a central mass or hilar enlargement on chest X-ray?",
         "central mass hilar lymphadenopathy small cell carcinoma"),
        ("Do you have a long heavy smoking history?",
         "heavy smoker 40 pack years small cell lung cancer"),
    ],
    "pulmonary_embolism": [
        ("Did the breathlessness start very suddenly?",
         "sudden onset dyspnoea pulmonary embolism"),
        ("Do you have leg pain and swelling suggesting a clot?",
         "dvt leg swelling calf pain pulmonary embolism"),
        ("Have you had recent surgery, a long flight, or prolonged bed rest?",
         "immobilization surgery long haul flight dvt risk pe"),
    ],
    "pleural_effusion": [
        ("Do you have dullness when the doctor taps your chest at the base?",
         "stony dull percussion base pleural effusion"),
        ("Has an ultrasound or X-ray shown fluid around the lung?",
         "fluid lung ultrasound chest x-ray pleural effusion"),
        ("Do you have an underlying condition like heart failure or cancer?",
         "heart failure malignancy cause pleural effusion"),
    ],
}

# ── Discriminating question selector ─────────────────────────────────────
# For each pair of diseases, which question best separates them
DISCRIMINATING_PAIRS = {
    frozenset(["dengue","malaria"]):
        ("Do you have chills and rigors before the fever, or is the fever more constant?",
         "cyclical fever chills rigors"),
    frozenset(["stroke","migraine"]):
        ("Did the symptoms start suddenly in seconds, or build up over 20-30 minutes?",
         "sudden onset seconds stroke"),
    frozenset(["pneumonia","tuberculosis"]):
        ("Has the cough been going on for more than 3 weeks, or did it start recently?",
         "prolonged cough afb sputum tuberculosis"),
    frozenset(["asthma","copd"]):
        ("Did breathing problems start in childhood, or in middle age after years of smoking?",
         "childhood onset reversible asthma"),
    frozenset(["meningitis","migraine"]):
        ("Is your neck stiff — can you touch your chin to your chest?",
         "neck stiffness nuchal rigidity meningitis"),
    frozenset(["pulmonary_embolism","pneumonia"]):
        ("Did the breathlessness start suddenly in seconds, or gradually with fever?",
         "sudden dyspnoea pleuritic pe"),
    frozenset(["tuberculosis","lung_carcinoma_small_cell"]):
        ("Have you noticed unexplained weight loss and night sweats, or just a chronic cough?",
         "night sweats cachexia tuberculosis"),
    frozenset(["malaria","japanese_encephalitis"]):
        ("Do you have periods of intense shivering (rigors), or are you feeling confused and drowsy?",
         "rigors malaria drowsy japanese encephalitis"),
    frozenset(["scrub_typhus","leptospirosis"]):
        ("Do you have a small black scab (eschar) or have you been in contact with floodwater?",
         "eschar scrub typhus floodwater leptospirosis"),
    frozenset(["dementia","alzheimers"]):
        ("Did the memory problems start very gradually over years, or more suddenly?",
         "gradual onset alzheimers vascular dementia"),
}


class ConversationalAgent:
    """
    Manages a 2-face dialogue session for disease refinement.

    Session state:
      - accumulated_text : grows with each patient answer
      - turn_count       : 0, 1, or 2
      - asked_questions  : prevents repeating questions
      - top_diseases     : current top predictions
    """

    CONFIDENCE_THRESHOLD = 0.72   # ask questions if below this
    MAX_TURNS            = 3

    def __init__(self, predictor_fn):
        """
        predictor_fn: callable that takes text → returns dict with
                      disease, confidence, top3 keys
        """
        self.predict = predictor_fn

    def start_session(self, initial_symptoms: str) -> dict:
        """
        Turn 0: Receive initial symptoms, make first prediction,
                decide whether to ask a follow-up question.
        """
        session = {
            "accumulated_text": initial_symptoms,
            "turn_count":       0,
            "asked_questions":  [],
            "history":          [{"role": "patient", "text": initial_symptoms}],
        }
        return self._process_turn(session)

    def continue_session(self, session: dict, patient_answer: str) -> dict:
        """
        Turn 1 or 2: Receive patient answer, append to context,
                     re-predict, optionally ask another question.
        """
        ans = patient_answer.lower().strip()
        is_positive = any(word in ans for word in ["yes", "yeah", "correct", "true", "present", "positive"])
        
        # KEYWORD AUGMENTATION: only inject clinical keywords if user says YES
        # prevents confusing BERT with conversational noise or negative sentence clauses
        if is_positive:
            kw = session.get("pending_keywords", "")
            if kw:
                session["accumulated_text"] += f" (Clinical markers confirmed: {kw})"
        
        session["turn_count"] += 1
        session["history"].append({"role": "patient", "text": patient_answer})
        return self._process_turn(session)

    def _process_turn(self, session: dict) -> dict:
        text       = session["accumulated_text"]
        turn       = session["turn_count"]
        prediction = self.predict(text)

        conf       = prediction.get("confidence", 0) / 100.0
        top3       = prediction.get("top3", [])
        top_names  = [d for d, _ in top3]

        session["last_prediction"] = prediction

        # Decisions: Only ask if confidence is low AND there is competition (Gap < 20%)
        # This prevents questions when 1 disease is clearly winning (e.g. 60% vs 30%).
        gap = 1.0
        if len(top3) >= 2:
            gap = (top3[0][1] - top3[1][1]) / 100.0

        should_ask = (
            conf < self.CONFIDENCE_THRESHOLD
            and gap < 0.20  # Competition Threshold: 20%
            and turn < self.MAX_TURNS
        )

        if should_ask:
            question, keywords = self._select_question(
                top_names, session["asked_questions"])

            if question:
                session["pending_question"]  = question
                session["pending_keywords"]  = keywords
                session["asked_questions"].append(question)
                session["history"].append(
                    {"role": "agent", "text": question})

                return {
                    "status":       "asking",
                    "question":     question,
                    "prediction":   prediction,
                    "turn":         turn,
                    "session":      session,
                    "hint":         (
                        f"Current best guess: {top3[0][0]} ({top3[0][1]}). "
                        f"Asking to improve accuracy."
                    ),
                }

        # No more questions — return final answer
        session["status"] = "complete"
        session["history"].append(
            {"role": "agent", "text": f"Final diagnosis: {prediction['disease']} "
                                       f"({prediction['confidence']} confidence)"})
        return {
            "status":     "complete",
            "prediction": prediction,
            "turn":       turn,
            "session":    session,
        }

    def _select_question(self, top_diseases: list,
                         already_asked: list) -> tuple:
        """
        Selects the most discriminating question for the current
        top differential. 
        Logic:
          1. Priority 1: A hardcoded 'Discriminating Pair' for Top 1 & Top 2.
          2. Priority 2: A hardcoded 'Discriminating Pair' for Top 1 & Top 3.
          3. Priority 3: A question from the Top 1 bank that contains keywords 
                         not found in the Top 2 or Top 3 banks (Unique Info Gain).
          4. Priority 4: A shuffled fallback from the top disease banks.
        """
        import random

        # Filtered top 3 for comparison
        candidates = top_diseases[:3]
        if not candidates: return None, None

        # ── Priority 1 & 2: Differentiating Pairs ────────────────────
        for i in [1, 2]:
            if len(candidates) > i:
                pair = frozenset([candidates[0], candidates[i]])
                if pair in DISCRIMINATING_PAIRS:
                    q, kw = DISCRIMINATING_PAIRS[pair]
                    if q not in already_asked:
                        return q, kw

        # ── Priority 3: Unique Clinical Markers (Information Gain) ───
        top1_qbank = QUESTION_BANK.get(candidates[0], [])
        other_kbanks = []
        for d in candidates[1:]:
            other_kbanks.extend([kw.lower() for _, kw in QUESTION_BANK.get(d, [])])
        
        unique_options = []
        for q, kw in top1_qbank:
            if q in already_asked: continue
            k_list = kw.lower().split()
            # If this question's markers are NOT shared by the other differential candidates
            if not any(k in " ".join(other_kbanks) for k in k_list):
                unique_options.append((q, kw))
        
        if unique_options:
            return random.choice(unique_options)

        # ── Priority 4: Shuffled Fallback ───────────────────────────
        all_options = []
        for d in candidates:
            for q, kw in QUESTION_BANK.get(d, []):
                if q not in already_asked:
                    all_options.append((q, kw))
        
        if all_options:
            random.shuffle(all_options)
            return all_options[0]

        return None, None


# ── Self-test ──────────────────────────────────────────────────────────────
def self_test():
    print("=" * 60)
    print("STEP 9a — CONVERSATIONAL AGENT SELF-TEST")
    print("=" * 60)

    # Mock predictor for testing without loading the full model
    MOCK_RESPONSES = {
        0: {"disease": "dengue", "confidence": 58.0,
            "top3": [("dengue",58.0),("malaria",22.0),("scrub_typhus",10.0)]},
        1: {"disease": "malaria", "confidence": 74.0,
            "top3": [("malaria",74.0),("dengue",14.0),("scrub_typhus",8.0)]},
        2: {"disease": "malaria", "confidence": 88.0,
            "top3": [("malaria",88.0),("dengue",7.0),("scrub_typhus",3.0)]},
    }
    call_count = {"n": 0}
    def mock_predict(text):
        r = MOCK_RESPONSES[min(call_count["n"], 2)]
        call_count["n"] += 1
        return r

    agent   = ConversationalAgent(mock_predict)

    print("\nTest case: 'fever and headache' — ambiguous input")
    result  = agent.start_session("I have fever and headache since 3 days")
    print(f"  Turn 0 status     : {result['status']}")
    print(f"  Initial prediction: {result['prediction']['disease']} "
          f"({result['prediction']['confidence']}%)")
    if result["status"] == "asking":
        print(f"  Agent question    : {result['question']}")

        result2 = agent.continue_session(
            result["session"],
            "Yes I have chills and rigors before the fever and I live near a forest")
        print(f"\n  Turn 1 status     : {result2['status']}")
        print(f"  Refined prediction: {result2['prediction']['disease']} "
              f"({result2['prediction']['confidence']}%)")
        if result2["status"] == "asking":
            print(f"  Agent question    : {result2['question']}")

            result3 = agent.continue_session(
                result2["session"],
                "Blood smear was done and it was positive")
            print(f"\n  Turn 2 status     : {result3['status']}")
            print(f"  Final prediction  : {result3['prediction']['disease']} "
                  f"({result3['prediction']['confidence']}%)")

    print("\n  Question bank coverage:")
    for disease, questions in QUESTION_BANK.items():
        print(f"    {disease:<40} {len(questions)} questions")

    print(f"\n  Discriminating pairs : {len(DISCRIMINATING_PAIRS)}")

    print("\n" + "=" * 60)
    print("STEP 9a COMPLETE — Conversational agent ready")
    print("  Import ConversationalAgent in healthai_predict_v4.py")
    print("=" * 60)


if __name__ == "__main__":
    self_test()
