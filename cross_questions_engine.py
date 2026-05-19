"""
HealthAI Cross-Question Engine
================================
Triggered when model confidence < 50% OR top-2 diseases are within 15% of each other.
Returns targeted clarifying questions based on which diseases are being confused.
"""

# ─── DISEASE PAIR CONFUSION MAP ───────────────────────────────────────────────
# Key = frozenset of two confused diseases
# Value = list of clarifying question dicts

CONFUSION_QUESTIONS = {

    # ── RESPIRATORY CONFUSIONS ─────────────────────────────────────────────────

    frozenset(["asthma", "copd"]): [
        {"id": "ac_1", "question": "How old are you, and have you ever smoked regularly?",
         "options": ["Under 40, non-smoker", "Under 40, smoker", "Over 40, smoker 10+ years", "Over 40, non-smoker"],
         "hint": "COPD almost always involves long-term smoking over 40; Asthma often starts young in non-smokers"},
        {"id": "ac_2", "question": "Do your breathing symptoms completely go away between episodes?",
         "options": ["Yes, completely normal between attacks", "Partially better but never fully normal", "No, always some breathlessness", "Varies"],
         "hint": "Asthma has full recovery between attacks; COPD has persistent airflow limitation"},
        {"id": "ac_3", "question": "Does your breathlessness get triggered by specific things like dust, pollen, cold air or exercise?",
         "options": ["Yes, clear triggers every time", "Sometimes", "No specific trigger", "Only after exertion"],
         "hint": "Clear allergen/exercise triggers strongly suggest Asthma"},
    ],

    frozenset(["asthma", "tuberculosis"]): [
        {"id": "at_1", "question": "How long have you had this cough?",
         "options": ["Less than 2 weeks", "2–4 weeks", "More than 3 weeks continuously", "On and off for months"],
         "hint": "TB cough persists > 3 weeks; Asthma cough is episodic"},
        {"id": "at_2", "question": "Have you noticed any blood or rust colour in your sputum?",
         "options": ["Yes, blood-streaked sputum", "No blood, just phlegm", "No sputum at all", "Unclear"],
         "hint": "Haemoptysis is a strong TB indicator"},
        {"id": "at_3", "question": "Have you had unexplained weight loss or drenching night sweats recently?",
         "options": ["Yes, both weight loss and night sweats", "Only night sweats", "Only weight loss", "Neither"],
         "hint": "Night sweats + weight loss are classic TB constitutional symptoms"},
        {"id": "at_4", "question": "Have you been in close contact with a TB patient or lived in a crowded area?",
         "options": ["Yes, household contact with TB patient", "Crowded housing / slum", "Healthcare worker", "None of these"],
         "hint": "TB exposure history is a key differentiator"},
    ],

    frozenset(["asthma", "pneumonia"]): [
        {"id": "ap_1", "question": "Did your breathing problem start suddenly with high fever and chills?",
         "options": ["Yes, sudden onset with high fever", "Gradual worsening over days", "No fever at all", "Low-grade fever only"],
         "hint": "Acute fever with sudden breathlessness points to Pneumonia"},
        {"id": "ap_2", "question": "Do you have chest pain that worsens when you breathe deeply or cough?",
         "options": ["Yes, sharp pain on deep breathing", "Dull chest tightness only", "No chest pain", "Pain on coughing only"],
         "hint": "Pleuritic chest pain is characteristic of Pneumonia"},
        {"id": "ap_3", "question": "Have you had similar breathing attacks before that went away on their own?",
         "options": ["Yes, recurrent attacks since childhood", "Yes, but this feels different/worse", "No, first time ever", "History of allergies"],
         "hint": "Recurrent episodic history favours Asthma"},
    ],

    frozenset(["copd", "tuberculosis"]): [
        {"id": "ct_1", "question": "How many years have you smoked, and how many cigarettes per day?",
         "options": ["20+ years, heavy smoker", "10–20 years", "Light smoker or ex-smoker", "Never smoked"],
         "hint": "Heavy long-term smoking strongly suggests COPD"},
        {"id": "ct_2", "question": "Have you coughed up blood at any point?",
         "options": ["Yes, blood in sputum", "No, only mucus/phlegm", "Rust-coloured sputum", "Dry cough only"],
         "hint": "Haemoptysis with constitutional symptoms = TB"},
        {"id": "ct_3", "question": "Is your breathlessness getting progressively worse over months/years or did it come with fever?",
         "options": ["Slowly worsening over years", "Worsened after fever episode", "Fever came first", "Always been there"],
         "hint": "Gradual progressive dyspnoea = COPD; fever onset = TB"},
    ],

    frozenset(["pneumonia", "tuberculosis"]): [
        {"id": "pt_1", "question": "For how many weeks have you had fever and cough?",
         "options": ["Less than 1 week", "1–2 weeks", "3–6 weeks", "More than 6 weeks"],
         "hint": "TB symptoms persist for weeks to months; Pneumonia is usually acute < 2 weeks"},
        {"id": "pt_2", "question": "Has your cough produced blood-stained or rust-coloured sputum?",
         "options": ["Yes, blood-streaked", "Rust coloured", "Yellow/green pus-like", "Clear or white"],
         "hint": "Haemoptysis in chronic cough = high TB suspicion"},
        {"id": "pt_3", "question": "Have you had significant weight loss over the past 1–2 months?",
         "options": ["Yes, lost 3–5 kg or more", "Slight loss", "No weight change", "Actually gained weight"],
         "hint": "Significant weight loss = TB constitutional symptom"},
    ],

    # ── VECTOR-BORNE CONFUSIONS ────────────────────────────────────────────────

    frozenset(["dengue", "malaria"]): [
        {"id": "dm_1", "question": "Have you had repeated cycles of fever — it rises, you sweat heavily, it breaks, then returns after hours?",
         "options": ["Yes, cyclic fever every 48–72 hours", "Fever is continuous high with no clear cycles", "Fever comes and goes randomly", "Fever mostly at night"],
         "hint": "Cyclic fever with rigors and sweating is classic Malaria"},
        {"id": "dm_2", "question": "Do you have severe pain behind your eyes (retro-orbital pain) when moving your eyes?",
         "options": ["Yes, severe pain behind eyes", "General headache only", "No headache", "Mild eye discomfort"],
         "hint": "Retro-orbital pain is a hallmark of Dengue"},
        {"id": "dm_3", "question": "Have you noticed any skin rash or bleeding (from gums, nose, or urine)?",
         "options": ["Yes, skin rash appeared", "Yes, bleeding gums or nose", "Blood in urine", "No rash or bleeding"],
         "hint": "Dengue rash and mucosal bleeding are strong Dengue indicators"},
        {"id": "dm_4", "question": "Did your platelet count come back very low (below 100,000)?",
         "options": ["Yes, platelets below 1 lakh", "Platelets borderline 1–1.5 lakh", "Normal platelets", "Not tested yet"],
         "hint": "Severe thrombocytopenia (platelets <1 lakh) is more characteristic of Dengue"},
    ],

    frozenset(["dengue", "chikungunya"]): [
        {"id": "dc_1", "question": "How severe is your joint pain and where is it?",
         "options": ["Severe joint pain in multiple joints (wrists, ankles, fingers)", "Mild joint/muscle ache", "No joint pain, mostly body ache", "One joint only"],
         "hint": "Debilitating polyarthritis in multiple small joints = Chikungunya"},
        {"id": "dc_2", "question": "Are your joints visibly swollen and stiff, especially in the morning?",
         "options": ["Yes, swollen and very stiff in morning", "Some swelling, not stiff", "No swelling", "Stiffness only"],
         "hint": "Morning joint stiffness and swelling = strong Chikungunya sign"},
        {"id": "dc_3", "question": "Have you had a nose bleed, gum bleed, or any unusual bleeding?",
         "options": ["Yes, bleeding from gums or nose", "Blood in vomit or stool", "No bleeding anywhere", "Minor bruising only"],
         "hint": "Mucosal bleeding and severe thrombocytopenia = Dengue"},
    ],

    frozenset(["malaria", "chikungunya"]): [
        {"id": "mc_1", "question": "Do you have severe joint pain that is making it hard to walk or move your hands?",
         "options": ["Yes, cannot bend fingers or walk properly", "Moderate joint ache", "Muscle pain but joints OK", "No joint issues"],
         "hint": "Incapacitating joint pain = Chikungunya"},
        {"id": "mc_2", "question": "Do you have cyclical fever — fever, then heavy sweating, then it breaks for a few hours before returning?",
         "options": ["Yes, clear cycles every 48 hours", "Yes, cycles every 72 hours", "Fever is constant", "Irregular pattern"],
         "hint": "Cyclical fever with rigors = Malaria"},
    ],

    frozenset(["malaria", "kala_azar"]): [
        {"id": "mk_1", "question": "For how many weeks or months have you had this fever?",
         "options": ["Less than 2 weeks", "2–4 weeks", "1–3 months", "More than 3 months"],
         "hint": "Kala-Azar causes prolonged fever for weeks to months; Malaria is usually acute"},
        {"id": "mk_2", "question": "Have you noticed any darkening of your skin, especially on the face and hands?",
         "options": ["Yes, skin noticeably darker", "Some discolouration", "No skin changes", "Skin is pale/yellow"],
         "hint": "Progressive skin darkening (hyperpigmentation) is pathognomonic of Kala-Azar"},
        {"id": "mk_3", "question": "Do you live in or recently visited Bihar, Jharkhand or eastern UP (endemic zone)?",
         "options": ["Yes, live in Bihar/Jharkhand", "Recently visited those areas", "No, different state", "Not sure"],
         "hint": "Kala-Azar is highly endemic in Bihar and Jharkhand"},
    ],

    frozenset(["dengue", "scrub_typhus"]): [
        {"id": "ds_1", "question": "Have you found a small black scab or painless dark sore anywhere on your body (armpits, groin, behind ears)?",
         "options": ["Yes, found a black scab/sore", "Small sore but not black", "No such sore", "Not checked properly"],
         "hint": "Eschar (black necrotic scab at bite site) is pathognomonic for Scrub Typhus"},
        {"id": "ds_2", "question": "Have you been to forested, grassy or rural areas recently?",
         "options": ["Yes, jungle or bush area within 3 weeks", "Rural farmland", "Urban area only", "Not sure"],
         "hint": "Scrub Typhus transmission happens in scrubland through chigger mite bites"},
    ],

    frozenset(["malaria", "scrub_typhus"]): [
        {"id": "ms_1", "question": "Do you have a small black crusty sore or scab on your body that does not hurt?",
         "options": ["Yes, black scab found", "Rash but no scab", "No sore or scab", "Have not checked"],
         "hint": "Eschar at chigger bite site is pathognomonic of Scrub Typhus"},
        {"id": "ms_2", "question": "Did you have RDT (rapid malaria test) done and what was the result?",
         "options": ["RDT positive for Plasmodium", "RDT negative", "Not tested yet", "Test was inconclusive"],
         "hint": "Negative RDT with eschar = Scrub Typhus; Positive RDT = Malaria"},
    ],

    # ── NEUROLOGICAL CONFUSIONS ────────────────────────────────────────────────

    frozenset(["epilepsy", "stroke"]): [
        {"id": "es_1", "question": "Did your symptoms (weakness, confusion, speech problem) develop suddenly within seconds to minutes?",
         "options": ["Yes, sudden onset within seconds", "Gradual over minutes", "After a convulsion/shaking episode", "Slowly over hours"],
         "hint": "Sudden focal onset = Stroke; post-seizure weakness = Epilepsy (Todd's palsy)"},
        {"id": "es_2", "question": "Did you have body shaking, jerking, or convulsions at any point?",
         "options": ["Yes, full body shaking/jerking", "One side of body jerking", "No shaking at all", "Brief muscle stiffness only"],
         "hint": "Tonic-clonic convulsions with post-ictal confusion = Epilepsy"},
        {"id": "es_3", "question": "Do you have any risk factors — high blood pressure, diabetes, high cholesterol, or heart disease?",
         "options": ["Yes, hypertension and/or diabetes", "High cholesterol or heart disease", "Previous mini-stroke (TIA)", "None of these"],
         "hint": "Vascular risk factors strongly suggest Stroke"},
        {"id": "es_4", "question": "How old are you, and have you had any similar episodes before?",
         "options": ["Under 30, first episode", "Under 30, recurrent episodes", "Over 50, first episode", "Over 50, recurrent episodes"],
         "hint": "Young + recurrent = Epilepsy; Older + first episode + risk factors = Stroke"},
    ],

    frozenset(["epilepsy", "migraine"]): [
        {"id": "em_1", "question": "After the episode, did you feel very tired, confused, or sleep for a long time?",
         "options": ["Yes, deeply confused and slept for hours", "Tired but aware", "Headache started after episode", "Recovered quickly within minutes"],
         "hint": "Prolonged post-ictal confusion/sleep = Epilepsy"},
        {"id": "em_2", "question": "Do you have a severe one-sided throbbing headache with nausea and sensitivity to light?",
         "options": ["Yes, severe throbbing headache + light sensitivity", "Headache without throbbing", "No headache at all", "Headache both sides"],
         "hint": "Unilateral throbbing headache + photophobia = Migraine"},
        {"id": "em_3", "question": "Did you bite your tongue or lose control of your bladder during the episode?",
         "options": ["Yes, tongue bite and/or urinary incontinence", "Tongue bite only", "Neither", "Loss of consciousness but no bite"],
         "hint": "Tongue bite + urinary incontinence = classic Grand Mal Epilepsy"},
    ],

    frozenset(["migraine", "stroke"]): [
        {"id": "mst_1", "question": "Is the weakness, numbness or speech problem still present after the headache started?",
         "options": ["Yes, still have weakness/numbness now", "Came and went within 1 hour", "No weakness, only headache", "Weakness before headache"],
         "hint": "Persistent focal deficit > 1 hour = Stroke until proven otherwise"},
        {"id": "mst_2", "question": "Have you had migraines before? Is this headache different from your usual migraines?",
         "options": ["Yes, same as usual migraines", "Yes, but this is far more severe — worst of my life", "No history of migraines", "Similar to past but longer"],
         "hint": "Worst headache of life (thunderclap) = Subarachnoid haemorrhage/Stroke"},
        {"id": "mst_3", "question": "Are you above 50 with high blood pressure or diabetes?",
         "options": ["Yes, above 50 with BP/diabetes", "Above 50 but no BP/diabetes", "Below 50", "Not sure about BP"],
         "hint": "Vascular risk factors shift suspicion strongly toward Stroke"},
    ],

    frozenset(["dementia", "parkinsons"]): [
        {"id": "dp_1", "question": "What was the FIRST symptom you or your family noticed?",
         "options": ["Memory loss and forgetting recent events", "Tremor/shaking of hand at rest", "Slowness of movement, stiffness", "Balance problems and falls"],
         "hint": "Memory loss first = Alzheimer's Dementia; Tremor/movement first = Parkinson's"},
        {"id": "dp_2", "question": "Is there a noticeable tremor (shaking) in the hands when resting?",
         "options": ["Yes, pill-rolling tremor at rest", "Tremor only when moving", "No tremor", "Tremor in both hands"],
         "hint": "Resting pill-rolling tremor is the hallmark of Parkinson's Disease"},
        {"id": "dp_3", "question": "Has walking become shuffling, with small steps, and is the person stooping forward?",
         "options": ["Yes, shuffling gait, stooped posture", "Unsteady but normal stride length", "Normal walking", "Uses walker due to weakness"],
         "hint": "Festinating shuffling gait = Parkinson's"},
    ],

    frozenset(["epilepsy", "japanese_encephalitis"]): [
        {"id": "ej_1", "question": "Is there a high fever along with the seizures or confusion?",
         "options": ["Yes, high fever 39–40°C with seizures", "Low-grade fever only", "No fever at all", "Fever came after seizures"],
         "hint": "Seizures + high fever + altered consciousness = Japanese Encephalitis"},
        {"id": "ej_2", "question": "Are you from UP, Bihar, or any area currently reporting Japanese Encephalitis cases?",
         "options": ["Yes, live in endemic zone", "Recently visited UP/Bihar during monsoon", "No, different region", "Not sure"],
         "hint": "JE is endemic in Eastern UP/Bihar, seasonal (July–October)"},
        {"id": "ej_3", "question": "Has the patient become progressively more drowsy, confused or unconscious over hours?",
         "options": ["Yes, progressive deterioration", "Confusion only after seizure", "Alert between seizures", "Unconscious throughout"],
         "hint": "Progressive encephalopathy = JE; clear consciousness between seizures = Epilepsy"},
    ],

    frozenset(["stroke", "japanese_encephalitis"]): [
        {"id": "sj_1", "question": "Is there a high fever accompanying the neurological symptoms?",
         "options": ["Yes, high fever with confusion/weakness", "No fever at all", "Low fever only", "Fever came after symptoms"],
         "hint": "Fever + neurological signs = JE; no fever = Stroke"},
        {"id": "sj_2", "question": "Are there any unusual movements like writhing, involuntary movements of limbs?",
         "options": ["Yes, writhing/involuntary movements", "Only weakness, no abnormal movements", "Tremors", "No abnormal movements"],
         "hint": "Choreoathetosis (involuntary writhing) is characteristic of Japanese Encephalitis"},
    ],

    frozenset(["diabetic_neuropathy", "stroke"]): [
        {"id": "dns_1", "question": "Are you a known diabetic? For how many years?",
         "options": ["Yes, diabetic for 5+ years", "Yes, diabetic < 5 years", "Recently diagnosed diabetic", "Not diabetic"],
         "hint": "Long-standing diabetes (5+ years) is the primary risk factor for diabetic neuropathy"},
        {"id": "dns_2", "question": "Is the numbness or tingling in both feet/legs equally, or only on one side of the body?",
         "options": ["Both feet equally affected", "Both hands and feet", "Only one side of body", "One arm and one leg same side"],
         "hint": "Bilateral symmetrical = Diabetic Neuropathy; one-sided body = Stroke"},
        {"id": "dns_3", "question": "Did the symptoms come on suddenly (within minutes) or develop gradually over months?",
         "options": ["Suddenly within minutes", "Over days", "Gradually over months/years", "Present for years, getting worse"],
         "hint": "Gradual bilateral progression = Neuropathy; sudden onset = Stroke"},
    ],

    frozenset(["copd", "pneumonia"]): [
        {"id": "cp_1", "question": "Did your symptoms worsen suddenly with high fever in the last 1–2 days?",
         "options": ["Yes, sudden high fever and worsening in 24–48 hours", "Gradually worse over weeks", "No fever", "Low-grade fever for weeks"],
         "hint": "Acute deterioration with high fever = Pneumonia; chronic gradual = COPD"},
        {"id": "cp_2", "question": "How many years have you been a smoker?",
         "options": ["20+ years, heavy smoker", "10–20 years", "Less than 10 years", "Never smoked"],
         "hint": "Long-term heavy smoking is the primary COPD risk factor"},
        {"id": "cp_3", "question": "What colour is your sputum now versus your usual?",
         "options": ["Suddenly turned yellow/green or rusty", "Always been yellowish", "Clear/white as usual", "Increased amount but same colour"],
         "hint": "Sudden change to purulent sputum = acute Pneumonia infection"},
    ],
}

# ─── SINGLE-DISEASE LOW CONFIDENCE QUESTIONS ─────────────────────────────────
# Used when only ONE disease is predicted but confidence is low

SINGLE_DISEASE_QUESTIONS = {
    "dengue": [
        {"id": "sd_dengue_1", "question": "When exactly did the fever start and how high has it gone?",
         "options": ["Started 1–2 days ago, above 104°F", "Started 3–5 days ago, 102–104°F", "More than 5 days ago", "Low-grade fever only"],
         "hint": "Dengue typically peaks in first 3 days"},
        {"id": "sd_dengue_2", "question": "Have you done an NS1 antigen test or platelet count?",
         "options": ["NS1 positive", "NS1 negative, platelets low", "Platelets below 1 lakh", "Not tested yet"],
         "hint": "NS1 antigen is positive in first 5 days of Dengue"},
    ],
    "tuberculosis": [
        {"id": "sd_tb_1", "question": "Have you done a sputum test or chest X-ray?",
         "options": ["AFB/sputum test positive", "Chest X-ray shows shadows", "CBNAAT/GeneXpert positive", "Not tested yet"],
         "hint": "AFB smear and CBNAAT are gold standards for TB"},
        {"id": "sd_tb_2", "question": "Has anyone in your home or close contacts been diagnosed with TB?",
         "options": ["Yes, household contact", "Workplace contact", "No known contact", "Not sure"],
         "hint": "Close TB contact history significantly raises probability"},
    ],
    "malaria": [
        {"id": "sd_malaria_1", "question": "Have you done a malaria RDT (rapid test) or blood smear?",
         "options": ["RDT positive", "Smear positive — Plasmodium seen", "Both positive", "Not tested yet"],
         "hint": "Positive RDT or smear confirms Malaria diagnosis"},
    ],
    "stroke": [
        {"id": "sd_stroke_1", "question": "URGENT — Is the patient able to smile evenly on both sides, raise both arms equally, and speak clearly RIGHT NOW?",
         "options": ["No — face drooping / one arm weak / speech slurred", "Yes, all three normal", "One or two of these affected", "Cannot assess"],
         "hint": "FAST positive = Stroke emergency — go to hospital immediately"},
    ],
    "asthma": [
        {"id": "sd_asthma_1", "question": "Does using a Salbutamol inhaler (Asthalin) relieve your breathing within 15 minutes?",
         "options": ["Yes, inhaler gives quick relief", "Partial relief only", "No relief from inhaler", "Never tried inhaler"],
         "hint": "Bronchodilator reversibility is the key marker for Asthma"},
    ],
}

# ─── LOGIC TO SELECT QUESTIONS ────────────────────────────────────────────────

def get_cross_questions(top3: list, confidence_threshold: float = 0.50) -> dict:
    """
    top3: list of dicts with 'disease' and 'confidence' keys
    Returns: { 'should_ask': bool, 'reason': str, 'questions': list, 'confused_pair': list }
    """
    if not top3:
        return {"should_ask": False, "questions": []}

    top1 = top3[0]
    top2 = top3[1] if len(top3) > 1 else None

    # Condition 1: Low confidence on top prediction
    low_confidence = top1["confidence"] < confidence_threshold

    # Condition 2: Top-2 are too close (within 15 percentage points)
    close_predictions = (
        top2 is not None and
        (top1["confidence"] - top2["confidence"]) < 0.15
    )

    if not (low_confidence or close_predictions):
        return {"should_ask": False, "questions": []}

    reason = []
    if low_confidence:
        reason.append(f"confidence only {top1['confidence']*100:.0f}%")
    if close_predictions:
        reason.append(f"{top1['disease']} and {top2['disease']} are very close")

    # Try to find confusion-specific questions
    if top2:
        pair = frozenset([top1["disease"], top2["disease"]])
        if pair in CONFUSION_QUESTIONS:
            questions = CONFUSION_QUESTIONS[pair][:3]  # max 3 questions
            return {
                "should_ask": True,
                "reason": " | ".join(reason),
                "confused_pair": [top1["disease"], top2["disease"]],
                "questions": questions,
            }

    # Fall back to single-disease questions
    if top1["disease"] in SINGLE_DISEASE_QUESTIONS:
        questions = SINGLE_DISEASE_QUESTIONS[top1["disease"]][:2]
        return {
            "should_ask": True,
            "reason": " | ".join(reason),
            "confused_pair": [top1["disease"]],
            "questions": questions,
        }

    # Generic fallback
    return {
        "should_ask": True,
        "reason": " | ".join(reason),
        "confused_pair": [top1["disease"]],
        "questions": [
            {"id": "generic_1",
             "question": "For how many days have you been experiencing these symptoms?",
             "options": ["1–3 days", "4–7 days", "1–3 weeks", "More than 3 weeks"],
             "hint": "Duration helps narrow down the diagnosis"},
            {"id": "generic_2",
             "question": "Do you have any chronic conditions — diabetes, hypertension, or heart disease?",
             "options": ["Diabetes", "Hypertension", "Heart disease", "None"],
             "hint": "Underlying conditions change the disease probability significantly"},
        ],
    }


def refine_with_answers(original_top3: list, answers: dict, original_text: str) -> dict:
    """
    Re-score predictions after user answers cross questions.
    answers: { question_id: selected_option }
    Returns: updated prediction result
    """
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from healthai_predict import predict

    # Build enriched symptom text from original + answers
    answer_text = ""
    for qid, answer in answers.items():
        answer_text += f" {answer}"

    enriched_text = original_text + " " + answer_text
    result = predict(enriched_text)
    result["refined_from_answers"] = True
    result["answer_additions"] = answer_text.strip()
    return result


if __name__ == "__main__":
    # Test the engine
    print("=== Cross-Question Engine Test ===\n")

    # Simulate low confidence: dengue vs malaria
    test_top3_close = [
        {"disease": "dengue",   "display": "Dengue Fever",  "confidence": 0.42},
        {"disease": "malaria",  "display": "Malaria",       "confidence": 0.35},
        {"disease": "scrub_typhus","display":"Scrub Typhus","confidence": 0.12},
    ]
    result = get_cross_questions(test_top3_close, confidence_threshold=0.50)
    print(f"Should ask: {result['should_ask']}")
    print(f"Reason: {result.get('reason','')}")
    print(f"Confused pair: {result.get('confused_pair','')}")
    print("Questions:")
    for q in result.get("questions", []):
        print(f"  Q: {q['question']}")
        print(f"  Options: {q['options']}")
    print()

    # Simulate high confidence — no questions needed
    test_top3_high = [
        {"disease": "dengue", "display": "Dengue Fever", "confidence": 0.97},
        {"disease": "malaria","display": "Malaria",      "confidence": 0.02},
        {"disease": "asthma", "display": "Asthma",       "confidence": 0.01},
    ]
    result2 = get_cross_questions(test_top3_high)
    print(f"High confidence — Should ask: {result2['should_ask']} ✅ (expected False)")
