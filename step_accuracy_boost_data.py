"""
ACCURACY BOOST — Step 1: High-Quality Data Regeneration
=========================================================
Fixes Cause 1: Generic synthetic data with too much overlap.

Strategy:
  - 3,000 records per disease (3× previous)
  - 20-30 disease-SPECIFIC clinical phrases per disease
  - Bigrams and trigrams built into the text naturally
  - Negative sampling: each record explicitly EXCLUDES
    marker words from confusable diseases
  - Severity tiers: mild / moderate / severe / critical
  - Clinical context: lab values, imaging, exam findings

Expected improvement: +15-25% accuracy from data alone.

Run: python step_accuracy_boost_data.py
"""

import os, random, json
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RECORDS_PER_DISEASE = 3000

# ─────────────────────────────────────────────────────────────────────────
# DISEASE TEMPLATES — expert-level clinical specificity
# Each disease has:
#   core        : pathognomonic symptoms — ONLY this disease has these
#   supporting  : common but not unique symptoms
#   lab_markers : specific lab/imaging findings
#   clinical    : physical examination findings
#   negatives   : words that MUST NOT appear (anti-contamination)
# ─────────────────────────────────────────────────────────────────────────

TEMPLATES = {

"dengue": {
    "core": [
        "NS1 antigen positive on rapid test",
        "retro-orbital pain behind the eyes",
        "platelet count fell to 42000 thrombocytopenia",
        "tourniquet test positive with petechiae",
        "dengue IgM and IgG serology positive",
        "leucopenia with white cell count below 4000",
        "saddleback fever pattern biphasic",
        "skin rash maculopapular with islands of sparing",
        "plasma leakage pleural effusion ascites hemoconcentration",
        "haematocrit rise by more than 20 percent",
    ],
    "supporting": [
        "high grade fever 39 to 40 degrees for 5 days",
        "severe myalgia bone pain breakbone fever",
        "nausea and vomiting",
        "flushed face",
        "positive tourniquet test",
        "spontaneous bleeding gum bleed epistaxis",
    ],
    "lab_markers": [
        "NS1 antigen positive day 1 to 5",
        "platelet 35000 thrombocytopenia",
        "haematocrit 52 percent elevated",
        "dengue PCR positive",
        "SGOT SGPT mildly elevated",
        "WBC 2800 leucopenia",
    ],
    "clinical": [
        "flushed face conjunctival injection",
        "hepatomegaly liver tender on palpation",
        "positive Rumpel Leede test",
        "abdominal pain right hypochondrium",
    ],
    "negatives": ["malaria", "eschar", "seizure", "neck stiff", "wheeze", "sputum", "ns1 negative"],
},

"malaria": {
    "core": [
        "Plasmodium falciparum on thick blood smear",
        "malaria rapid diagnostic test RDT positive",
        "ring forms trophozoites on peripheral blood smear",
        "Plasmodium vivax gametocytes seen",
        "HRP2 antigen positive falciparum malaria",
        "artemisinin combination therapy ACT initiated",
        "fever with rigors and chills every 48 hours tertian pattern",
        "dense parasitaemia 3 percent on smear",
        "pLDH positive on malaria antigen test",
        "splenomegaly tender spleen palpable 4 cm below costal margin",
    ],
    "supporting": [
        "cyclical fever with chills and rigors",
        "sweating profuse after fever breaks",
        "anaemia haemoglobin 8 grams",
        "jaundice mild icterus",
        "travel to endemic forested area",
        "previous malaria episodes",
    ],
    "lab_markers": [
        "blood smear positive Plasmodium vivax",
        "haemoglobin 7.8 normocytic anaemia",
        "bilirubin 3.2 elevated indirect",
        "LDH elevated haemolysis",
        "reticulocyte count 4 percent",
    ],
    "clinical": [
        "splenomegaly palpable 5 cm below costal margin",
        "pallor conjunctival pallor",
        "mild jaundice scleral icterus",
    ],
    "negatives": ["ns1", "platelet", "dengue", "eschar", "neck stiff", "wheeze"],
},

"scrub_typhus": {
    "core": [
        "eschar painless black necrotic scab at bite site",
        "Orientia tsutsugamushi serology positive",
        "Weil Felix OXK titre 1:320 positive",
        "scrub typhus IgM ELISA positive",
        "eschar found in axilla groin behind ear",
        "mite bite trombicula mite exposure scrubland",
        "doxycycline dramatic clinical response within 48 hours",
        "regional lymphadenopathy near eschar",
        "rickettsial rash maculopapular centrifugal spread",
        "Weil Felix reaction OX2 OXK positive",
    ],
    "supporting": [
        "high fever persistent not responding to paracetamol",
        "headache severe retro-orbital",
        "generalised lymphadenopathy",
        "hepatosplenomegaly",
        "exposure to tall grass scrubland paddy fields",
    ],
    "lab_markers": [
        "scrub typhus rapid IgM positive",
        "Weil Felix OXK 1:640",
        "SGOT SGPT elevated hepatitis",
        "thrombocytopenia mild platelet 90000",
        "lymphocytosis relative",
    ],
    "clinical": [
        "eschar axilla right side painless black",
        "cervical lymphadenopathy",
        "hepatomegaly 3 cm",
    ],
    "negatives": ["ns1", "blood smear", "dengue", "neck stiff", "wheeze", "platelet 40000"],
},

"chikungunya": {
    "core": [
        "polyarthritis bilateral symmetric joint swelling",
        "chikungunya IgM serology positive",
        "debilitating joint pain wrists ankles knees",
        "arthralgia persisting months post-fever chronic phase",
        "chikungunya virus PCR positive first 5 days",
        "symmetric arthritis small joints hands feet",
        "joint pain so severe unable to walk",
        "post-chikungunya arthritis lasting 6 months",
        "bilateral ankle swelling with severe pain",
        "morning stiffness lasting more than 1 hour",
    ],
    "supporting": [
        "sudden onset high fever 39 degrees",
        "skin rash maculopapular after fever defervescence",
        "conjunctivitis bilateral",
        "lymphadenopathy cervical",
    ],
    "lab_markers": [
        "chikungunya IgM ELISA positive",
        "chikungunya PCR positive",
        "mild thrombocytopenia platelet 120000",
        "CRP elevated acute phase reactant",
    ],
    "clinical": [
        "bilateral wrist swelling tenderness",
        "metacarpophalangeal MCP joint swelling",
        "ankle periarticular edema",
    ],
    "negatives": ["ns1", "malaria smear", "eschar", "neck stiff", "wheeze", "seizure"],
},

"leptospirosis": {
    "core": [
        "leptospira MAT microscopic agglutination test positive",
        "leptospira IgM ELISA positive",
        "Weil disease jaundice renal failure haemorrhage triad",
        "conjunctival suffusion bilateral red eyes without discharge",
        "calf muscle tenderness myalgia gastrocnemius",
        "exposure to floodwater rat urine contaminated water",
        "acute renal failure creatinine rising",
        "haemoptysis pulmonary haemorrhage leptospirosis",
        "uveitis anterior chamber inflammation",
        "leptospiraemia bacteraemia blood culture positive",
    ],
    "supporting": [
        "sudden onset fever chills",
        "severe headache",
        "jaundice bilirubin elevated",
        "oliguria urine output reduced",
        "wading in floodwater occupational exposure",
    ],
    "lab_markers": [
        "creatinine 4.5 acute kidney injury",
        "bilirubin 8 obstructive jaundice",
        "CPK elevated rhabdomyolysis",
        "urine bile salts positive",
        "leptospira dark field microscopy positive",
    ],
    "clinical": [
        "scleral icterus conjunctival suffusion",
        "calf tenderness bilateral",
        "hepatomegaly jaundice",
        "oliguria anuria renal impairment",
    ],
    "negatives": ["ns1", "eschar", "smear", "neck stiff", "wheeze", "seizure"],
},

"japanese_encephalitis": {
    "core": [
        "Japanese encephalitis virus IgM CSF positive",
        "JE IgM serology ELISA positive",
        "encephalitis altered sensorium confusion",
        "extrapyramidal signs parkinsonian features JE",
        "acute flaccid paralysis polio-like JE",
        "pig farming rice field mosquito Culex exposure",
        "MRI T2 hyperintensity thalamus basal ganglia",
        "JE vaccination not received",
        "acute encephalitis syndrome AES cluster",
        "movement disorder choreoathetosis in JE",
    ],
    "supporting": [
        "high fever prodrome 2 to 3 days",
        "seizures generalised tonic clonic",
        "coma Glasgow coma scale reduced",
        "meningismus neck stiffness",
        "rural area paddy fields",
    ],
    "lab_markers": [
        "CSF pleocytosis lymphocytic",
        "CSF protein elevated 120 mg",
        "JE IgM CSF positive",
        "EEG diffuse slowing delta waves",
    ],
    "clinical": [
        "extrapyramidal rigidity cogwheel",
        "upward gaze palsy",
        "flaccid paralysis one limb",
    ],
    "negatives": ["ns1", "eschar", "smear", "wheeze", "joint pain", "jaundice"],
},

"stroke": {
    "core": [
        "sudden onset hemiplegia right arm leg weakness",
        "CT brain hypodense area left MCA territory infarct",
        "NIHSS score 14 moderate stroke",
        "facial droop unilateral right side",
        "dysphasia expressive Broca area infarct",
        "MRI DWI diffusion restriction acute ischaemic stroke",
        "thrombolysis tPA administered within 4.5 hours",
        "carotid Doppler 80 percent stenosis",
        "atrial fibrillation cardioembolic stroke",
        "FAST positive face arm speech time",
    ],
    "supporting": [
        "sudden onset within seconds to minutes",
        "hypertension blood pressure 180 over 110",
        "diabetes mellitus risk factor",
        "smoking history 30 pack years",
        "loss of consciousness brief",
    ],
    "lab_markers": [
        "CT brain infarct hypodense",
        "MRI stroke DWI positive",
        "ECG atrial fibrillation",
        "carotid stenosis on Doppler",
        "HbA1c 9.2 diabetic",
    ],
    "clinical": [
        "hemiplegia left arm leg",
        "facial asymmetry right sided",
        "power 1 out of 5 upper limb",
        "Babinski positive upgoing plantar",
    ],
    "negatives": ["eschar", "ns1", "smear", "wheeze", "joint pain", "fever dengue"],
},

"epilepsy": {
    "core": [
        "generalised tonic clonic seizure witnessed",
        "EEG spike and wave discharge epileptiform",
        "levetiracetam sodium valproate antiepileptic prescribed",
        "postictal confusion Todd paralysis after seizure",
        "absence seizure staring episode 10 seconds",
        "temporal lobe epilepsy hippocampal sclerosis MRI",
        "juvenile myoclonic epilepsy morning myoclonus",
        "seizure 3 to 4 per month poorly controlled",
        "MRI mesial temporal sclerosis right hippocampus",
        "focal aware seizure with automatisms lip smacking",
    ],
    "supporting": [
        "tongue bite post-seizure",
        "urinary incontinence during episode",
        "family history of seizures",
        "loss of consciousness with convulsions",
        "aura before seizure epigastric rising sensation",
    ],
    "lab_markers": [
        "EEG 3 Hz spike wave absence",
        "MRI temporal lobe sclerosis",
        "valproate level therapeutic",
        "sodium 128 seizure trigger",
    ],
    "clinical": [
        "postictal drowsiness confused",
        "tongue laceration lateral border",
        "post-ictal Todd paresis right arm",
    ],
    "negatives": ["eschar", "ns1", "smear", "wheeze", "neck stiff meningismus", "stroke acute onset"],
},

"migraine": {
    "core": [
        "unilateral throbbing headache right temporal",
        "photophobia phonophobia nausea vomiting migraine",
        "visual aura scintillating scotoma zigzag fortification spectra",
        "migraine with aura 20 minutes visual disturbance",
        "triptan sumatriptan completely relieved headache",
        "attacks 2 to 3 per month lasting 4 to 72 hours",
        "ICHD criteria migraine diagnosis confirmed",
        "menstrual migraine perimenstrual attacks",
        "chronic migraine more than 15 days per month",
        "migraine preventive topiramate propranolol started",
    ],
    "supporting": [
        "pulsating headache one sided",
        "nausea vomiting during attack",
        "aggravated by physical activity",
        "relief in dark quiet room",
        "family history of migraine",
    ],
    "lab_markers": [
        "MRI brain normal no lesion",
        "CT brain no haemorrhage",
        "normal neurological examination",
        "triptan responsive headache",
    ],
    "clinical": [
        "neck tenderness muscle tightness",
        "normal fundus no papilloedema",
        "pain score 8 out of 10 VAS",
    ],
    "negatives": ["eschar", "ns1", "smear", "wheeze", "neck stiffness meningeal", "seizure", "sudden onset stroke"],
},

"meningitis": {
    "core": [
        "neck stiffness nuchal rigidity cannot flex neck",
        "Kernig sign positive cannot extend knee",
        "Brudzinski sign positive bilateral",
        "CSF cloudy turbid purulent bacterial meningitis",
        "CSF glucose low 20 mg dl ratio less than 0.4",
        "CSF protein 500 mg dl very elevated",
        "CSF gram positive diplococci Streptococcus pneumoniae",
        "non-blanching petechial purpuric rash meningococcal",
        "CSF pleocytosis 5000 neutrophils",
        "lumbar puncture opening pressure 400 mm water",
    ],
    "supporting": [
        "high fever 40 degrees sudden onset",
        "severe headache worst ever",
        "photophobia cannot tolerate light",
        "phonophobia noise sensitivity",
        "vomiting projectile",
    ],
    "lab_markers": [
        "CSF culture Neisseria meningitidis",
        "blood culture positive bacteraemia",
        "CRP 300 elevated",
        "procalcitonin 50 bacterial sepsis",
        "CT brain no shift safe LP",
    ],
    "clinical": [
        "neck rigidity unable to touch chin to chest",
        "Kernig positive bilateral",
        "petechiae purpura non-blanching rash",
        "papilloedema fundus",
    ],
    "negatives": ["eschar", "ns1", "smear", "wheeze", "joint pain", "seizure EEG"],
},

"parkinsons": {
    "core": [
        "resting tremor pill rolling 4 to 6 Hz right hand",
        "bradykinesia slowness of movement festinant gait",
        "cogwheel rigidity lead pipe rigidity upper limb",
        "micrographia handwriting getting smaller",
        "levodopa carbidopa dramatic response on/off fluctuations",
        "shuffling festinant gait reduced arm swing",
        "hypomimia masked facies expressionless face",
        "DaTSCAN dopamine transporter reduced uptake",
        "postural instability retropulsion pull test positive",
        "anosmia loss of smell prodromal Parkinson's",
    ],
    "supporting": [
        "progressive worsening over years",
        "asymmetric onset right side first",
        "REM sleep behaviour disorder kicking in sleep",
        "constipation autonomic features",
        "depression anxiety non-motor features",
    ],
    "lab_markers": [
        "DaTSCAN abnormal striatal uptake",
        "MRI brain mild atrophy substantia nigra",
        "normal B12 thyroid excluded reversible causes",
    ],
    "clinical": [
        "resting tremor abolished by action",
        "cogwheel rigidity elbow wrist",
        "power normal despite slow movements",
    ],
    "negatives": ["eschar", "ns1", "smear", "wheeze", "neck stiff", "seizure sudden"],
},

"alzheimers": {
    "core": [
        "progressive episodic memory loss recent events forgotten",
        "MMSE 18 out of 30 mild to moderate cognitive impairment",
        "MoCA 16 out of 30 significant decline",
        "MRI hippocampal atrophy bilateral medial temporal",
        "amyloid PET positive beta-amyloid plaques",
        "tau protein elevated CSF phospho-tau 181",
        "donepezil rivastigmine acetylcholinesterase inhibitor started",
        "unable to recall three words after 5 minutes",
        "getting lost in familiar places spatial disorientation",
        "APOE epsilon 4 allele genetic risk factor",
    ],
    "supporting": [
        "gradual onset over months to years",
        "family carer reports forgetting names faces",
        "difficulty with instrumental ADL finances cooking",
        "word finding difficulty anomia",
        "age above 65 risk factor",
    ],
    "lab_markers": [
        "B12 folate thyroid normal reversible excluded",
        "MMSE 20 cognitive testing",
        "MRI medial temporal atrophy Scheltens scale 3",
        "CSF Abeta42 low tau elevated AD pattern",
    ],
    "clinical": [
        "disorientation to time date place",
        "constructional apraxia clock drawing test abnormal",
        "normal neurological examination no focal signs",
    ],
    "negatives": ["eschar", "ns1", "smear", "wheeze", "neck stiff", "tremor parkinsons"],
},

"tuberculosis": {
    "core": [
        "sputum AFB smear positive acid fast bacilli",
        "Mycobacterium tuberculosis culture positive Lowenstein Jensen",
        "GeneXpert MTB RIF positive rifampicin sensitive",
        "HRZE isoniazid rifampicin pyrazinamide ethambutol started",
        "cavitary lesion upper lobe chest X-ray",
        "Mantoux tuberculin skin test 20 mm positive",
        "IGRA interferon gamma release assay positive",
        "miliary shadows bilateral chest X-ray military TB",
        "hilar lymphadenopathy primary TB complex",
        "bronchoscopy BAL positive TB granuloma",
    ],
    "supporting": [
        "cough more than 3 weeks productive",
        "haemoptysis blood in sputum",
        "drenching night sweats",
        "significant weight loss 10 kg in 3 months",
        "low grade evening fever",
        "contact with known TB patient",
        "HIV positive immunocompromised",
    ],
    "lab_markers": [
        "sputum smear positive 2+ AFB",
        "ESR 110 elevated",
        "lymphocytic pleural effusion ADA elevated",
        "pleural biopsy granuloma caseating necrosis",
    ],
    "clinical": [
        "decreased breath sounds upper zone",
        "crackles post-tussive apical",
        "clubbing chronic hypoxia",
    ],
    "negatives": ["ns1", "malaria smear", "eschar", "seizure", "neck stiff purulent", "wheeze bronchodilator"],
},

"pneumonia": {
    "core": [
        "consolidation right lower lobe chest X-ray",
        "Streptococcus pneumoniae sputum culture positive",
        "lobar pneumonia crackles dullness percussion",
        "oxygen saturation 88 percent hypoxia",
        "CURB-65 score 3 severe community acquired pneumonia",
        "procalcitonin 12 bacterial pneumonia marker",
        "bronchial breathing aegophony right base",
        "amoxicillin clavulanate azithromycin antibiotic response",
        "CT chest ground glass consolidation",
        "Legionella urinary antigen positive atypical pneumonia",
    ],
    "supporting": [
        "fever 39 degrees productive cough",
        "purulent yellow-green sputum",
        "pleuritic chest pain worse on inspiration",
        "rapid respiratory rate 28 per minute",
        "rigors chills preceding fever",
    ],
    "lab_markers": [
        "WBC 18000 neutrophilia",
        "CRP 280 elevated",
        "blood culture Streptococcus pneumoniae",
        "procalcitonin 8.5",
        "PaO2 60 mmHg hypoxaemia",
    ],
    "clinical": [
        "dullness to percussion right base",
        "bronchial breathing right lower zone",
        "SpO2 89 percent room air",
    ],
    "negatives": ["ns1", "smear", "eschar", "neck stiff purulent", "seizure", "joint pain"],
},

"asthma": {
    "core": [
        "wheeze bilateral expiratory high-pitched",
        "FEV1 FVC ratio 0.64 obstructive pattern spirometry",
        "12 percent improvement FEV1 post-bronchodilator reversible",
        "peak expiratory flow rate 55 percent predicted",
        "salbutamol metered dose inhaler relieves wheeze",
        "eosinophil count 650 blood eosinophilia",
        "IgE total 450 IU elevated atopy",
        "skin prick test positive house dust mite",
        "FENO fractional exhaled nitric oxide 45 ppb elevated",
        "budesonide formoterol ICS LABA controller inhaler",
    ],
    "supporting": [
        "nocturnal cough waking from sleep",
        "trigger dust pollen cold air exercise",
        "personal history of eczema allergic rhinitis",
        "family history asthma",
        "breathlessness episodic comes and goes",
    ],
    "lab_markers": [
        "spirometry obstructive FEV1 FVC 0.65",
        "bronchodilator response 15 percent improvement",
        "peak flow morning dipping variability 25 percent",
        "total IgE 380 IU",
    ],
    "clinical": [
        "bilateral wheeze expiratory",
        "prolonged expiratory phase",
        "hyperinflated chest AP diameter increased",
    ],
    "negatives": ["ns1", "smear", "eschar", "neck stiff", "seizure", "platelet thrombocytopenia"],
},

"copd": {
    "core": [
        "FEV1 FVC ratio 0.58 post-bronchodilator irreversible obstruction",
        "FEV1 40 percent predicted GOLD stage 3 severe COPD",
        "emphysema hyperinflation CT chest low attenuation",
        "smoking 45 pack years primary risk factor COPD",
        "pursed lip breathing accessory muscles use",
        "tiotropium LAMA long acting muscarinic antagonist",
        "barrel chest hyperinflated AP diameter increased",
        "cor pulmonale right heart failure COPD complication",
        "hypercapnia PaCO2 55 mmHg type 2 respiratory failure",
        "home oxygen therapy 2 litres per minute",
    ],
    "supporting": [
        "progressive dyspnoea on exertion over years",
        "chronic productive cough morning",
        "recurrent exacerbations hospitalisation",
        "polycythaemia secondary hypoxia",
        "reduced exercise tolerance 50 metres",
    ],
    "lab_markers": [
        "ABG pH 7.35 PaCO2 52 hypercapnia",
        "SpO2 88 percent chronic",
        "polycythaemia Hb 18",
        "ECG P pulmonale right axis",
    ],
    "clinical": [
        "barrel chest hyperinflation",
        "reduced breath sounds globally",
        "pursed lip breathing",
        "pitting oedema cor pulmonale",
    ],
    "negatives": ["ns1", "smear", "eschar", "neck stiff", "seizure", "joint pain"],
},

"bronchitis": {
    "core": [
        "chronic productive cough 3 months for 2 consecutive years",
        "hypersecretion mucus excess mucopurulent sputum",
        "cough predominant symptom morning worse",
        "mucociliary clearance impaired bronchitis",
        "viral aetiology acute bronchitis rhinovirus",
        "no consolidation chest X-ray clear lungs",
        "normal spirometry excludes COPD asthma",
        "productive cough resolves with antibiotics",
        "recurrent bronchitis smoker",
        "airway inflammation without obstruction",
    ],
    "supporting": [
        "low grade fever mild",
        "clear or slightly yellow sputum",
        "post-nasal drip upper respiratory infection",
        "sore throat preceding bronchitis",
        "normal oxygen saturation",
    ],
    "lab_markers": [
        "normal spirometry FEV1 FVC above 0.7",
        "chest X-ray normal or minor bronchial markings",
        "CRP mildly elevated 30",
        "viral PCR rhinovirus positive",
    ],
    "clinical": [
        "normal chest auscultation or mild wheeze",
        "no focal consolidation",
        "mild tracheal tenderness",
    ],
    "negatives": ["ns1", "smear", "eschar", "neck stiff", "seizure", "FEV1 FVC 0.58"],
},

"alpha1_antitrypsin_deficiency": {
    "core": [
        "alpha-1 antitrypsin level 8 micromol per litre severely deficient",
        "ZZ phenotype Pi ZZ genotype alpha-1 antitrypsin deficiency",
        "panacinar emphysema lower lobe predominant CT chest",
        "early onset emphysema age 35 non-smoker",
        "alpha-1 antitrypsin augmentation therapy infusion",
        "liver cirrhosis PAS positive globules hepatocytes AAT",
        "family history emphysema liver disease siblings",
        "FEV1 38 percent emphysema young patient no smoking history",
        "serum protein electrophoresis absent alpha-1 band",
        "panniculitis painful skin nodules AAT deficiency",
    ],
    "supporting": [
        "breathlessness below 45 years non-smoker",
        "lower lobe predominant emphysema unusual pattern",
        "bronchiectasis recurrent infections",
        "liver function test abnormal raised ALT",
    ],
    "lab_markers": [
        "AAT level 6 severely low",
        "Pi ZZ genotype molecular testing",
        "CT lower lobe emphysema panacinar",
        "liver biopsy PAS diastase positive inclusions",
    ],
    "clinical": [
        "barrel chest young patient",
        "hepatomegaly liver disease",
        "club fingers",
    ],
    "negatives": ["ns1", "smear", "eschar", "neck stiff", "seizure", "FEV1 FVC post BD normal"],
},

"cystic_fibrosis": {
    "core": [
        "CFTR gene mutation delta F508 homozygous",
        "sweat chloride test 98 mmol per litre positive",
        "Pseudomonas aeruginosa chronic lung colonisation",
        "bronchiectasis bilateral upper lobe CT chest",
        "pancreatic exocrine insufficiency steatorrhoea",
        "newborn screening immunoreactive trypsinogen IRT elevated",
        "nasal polyps bilateral recurrent",
        "male infertility bilateral absence vas deferens CBAVD",
        "lumacaftor ivacaftor CFTR modulator therapy",
        "failure to thrive poor weight gain childhood",
    ],
    "supporting": [
        "chronic productive cough since childhood",
        "recurrent chest infections Staphylococcus aureus",
        "fatty malabsorptive stools",
        "clubbing digital",
        "salty taste on skin sweat",
    ],
    "lab_markers": [
        "sweat Cl 95 mEq positive diagnostic",
        "CFTR mutation analysis delta F508",
        "sputum Pseudomonas mucoid",
        "faecal elastase 50 pancreatic insufficiency",
    ],
    "clinical": [
        "clubbing all fingers",
        "crepitations bilateral upper zones",
        "nasal polyps on rhinoscopy",
    ],
    "negatives": ["ns1", "smear", "eschar", "neck stiff", "seizure", "FEV1 FVC normal"],
},

"lung_carcinoma_small_cell": {
    "core": [
        "small cell lung carcinoma bronchoscopy biopsy",
        "SIADH hyponatraemia 118 ectopic ADH secretion",
        "ectopic ACTH Cushing syndrome hypokalaemia alkalosis",
        "Lambert Eaton myasthenic syndrome proximal weakness",
        "superior vena cava syndrome arm face oedema",
        "neuron specific enolase NSE 250 elevated tumour marker",
        "PET scan extensive mediastinal hilar FDG uptake",
        "central hilar mass perihilar on chest X-ray",
        "limited or extensive stage small cell lung cancer",
        "etoposide cisplatin chemotherapy SCLC first line",
    ],
    "supporting": [
        "significant weight loss 15 kg cachexia",
        "haemoptysis blood-stained sputum",
        "hoarseness recurrent laryngeal nerve palsy",
        "heavy smoker 50 pack years",
        "bone pain metastases",
        "brain metastases confusion headache",
    ],
    "lab_markers": [
        "NSE 320 markedly elevated",
        "sodium 112 severe hyponatraemia",
        "cortisol unsuppressed Cushings ectopic",
        "CT mediastinal mass lymph nodes",
    ],
    "clinical": [
        "SVC obstruction facial plethora arm oedema",
        "proximal myopathy Lambert Eaton",
        "Horner syndrome ptosis miosis",
    ],
    "negatives": ["ns1", "smear", "eschar", "neck stiff", "seizure", "spirometry reversible"],
},

"pulmonary_embolism": {
    "core": [
        "D-dimer 4500 markedly elevated",
        "CT pulmonary angiography CTPA saddle embolus bilateral",
        "filling defect right main pulmonary artery CTPA",
        "Wells score 6 high probability PE",
        "deep vein thrombosis DVT proximal femoral",
        "S1Q3T3 pattern ECG right heart strain",
        "troponin 1.2 right ventricular strain PE",
        "echo right ventricle dilation McConnell sign",
        "unfractionated heparin apixaban anticoagulation PE",
        "V/Q scan ventilation perfusion mismatch high probability",
    ],
    "supporting": [
        "sudden onset breathlessness pleuritic chest pain",
        "tachycardia heart rate 118",
        "hypoxia SpO2 88 room air",
        "recent immobilisation surgery long haul flight",
        "leg swelling calf pain DVT",
    ],
    "lab_markers": [
        "D-dimer 5200 elevated",
        "ABG hypoxia hypocapnia",
        "troponin elevated right heart strain",
        "BNP elevated cardiac stress",
    ],
    "clinical": [
        "tachycardia 120 per minute",
        "reduced air entry right base pleurisy",
        "calf swelling DVT",
    ],
    "negatives": ["ns1", "smear", "eschar", "neck stiff", "seizure", "joint pain arthritis"],
},

"pleural_effusion": {
    "core": [
        "stony dull percussion note right base",
        "blunting costophrenic angle chest X-ray",
        "ultrasound guided thoracocentesis performed",
        "pleural fluid exudate Light criteria met",
        "pleural fluid LDH 600 protein 45 exudate",
        "thoracocentesis yielded 800 ml straw coloured fluid",
        "pleural biopsy adenocarcinoma malignant effusion",
        "pleural fluid lymphocytosis ADA 60 TB effusion",
        "pleural fluid glucose low 20 empyema",
        "pleurodesis talc chemical pleurodesis recurrent effusion",
    ],
    "supporting": [
        "dyspnoea progressive breathlessness",
        "reduced breath sounds dullness right base",
        "tracheal deviation away from effusion if massive",
        "underlying heart failure malignancy cause",
        "fever empyema parapneumonic",
    ],
    "lab_markers": [
        "protein pleural 4.5 LDH 580 exudate",
        "ADA 52 TB aetiology",
        "cytology malignant cells positive",
        "culture empyema Streptococcus milleri",
    ],
    "clinical": [
        "stony dullness on percussion",
        "absent breath sounds right base",
        "pleural rub on auscultation",
    ],
    "negatives": ["ns1", "smear", "eschar", "neck stiff", "seizure", "joint pain"],
},

}

# ─────────────────────────────────────────────────────────────────────────
# Record generation with severity tiers
# ─────────────────────────────────────────────────────────────────────────

SEVERITY_TIERS = {
    "mild":     ("mild", "early", "initial presentation", "outpatient"),
    "moderate": ("moderate", "progressive", "worsening", "inpatient"),
    "severe":   ("severe", "critical", "ICU", "emergency"),
}

ONSET_PHRASES = [
    "Patient presents with", "Presenting complaint:", "History:",
    "Referral for", "Assessment:", "Chief complaint:",
    "Admitted with", "Seen in OPD with", "Emergency presentation:",
    "Patient complains of",
]

DURATION_PHRASES = [
    "for {n} days", "for {n} weeks", "over {n} days",
    "since {n} days", "lasting {n} days", "duration {n} days",
    "progressive over {n} weeks",
]

def make_record(disease, template, record_id):
    onset    = random.choice(ONSET_PHRASES)
    severity = random.choice(list(SEVERITY_TIERS.keys()))
    sev_mod  = random.choice(SEVERITY_TIERS[severity])
    duration = random.choice(DURATION_PHRASES).format(n=random.randint(2, 60))

    # Always include 2-4 core (pathognomonic) phrases
    n_core = random.randint(2, min(4, len(template["core"])))
    cores  = random.sample(template["core"], k=n_core)

    # Include 2-4 supporting symptoms
    n_sup  = random.randint(2, min(4, len(template["supporting"])))
    sups   = random.sample(template["supporting"], k=n_sup)

    # Include 1-3 lab markers
    n_lab  = random.randint(1, min(3, len(template["lab_markers"])))
    labs   = random.sample(template["lab_markers"], k=n_lab)

    # Include 0-2 clinical findings
    n_clin = random.randint(0, min(2, len(template["clinical"])))
    clins  = random.sample(template["clinical"], k=n_clin)

    all_parts = cores + sups + labs + clins
    random.shuffle(all_parts)

    text = (f"{onset} {sev_mod} {all_parts[0]} {duration}. "
            + " ".join(all_parts[1:]) + ".")

    # Verify no negative contamination
    text_lower = text.lower()
    for neg in template.get("negatives", []):
        if neg.lower() in text_lower:
            # Remove contaminating word
            text = text.replace(neg, "")
            text = text.replace(neg.capitalize(), "")

    return text.strip()

# ─────────────────────────────────────────────────────────────────────────
# Generate all records
# ─────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("ACCURACY BOOST — HIGH QUALITY DATA GENERATION")
print("=" * 60)
print(f"  Records per disease : {RECORDS_PER_DISEASE}")
print(f"  Total diseases      : {len(TEMPLATES)}")
print(f"  Total records       : {len(TEMPLATES) * RECORDS_PER_DISEASE:,}")
print()

rows = []
for disease, template in TEMPLATES.items():
    for i in range(RECORDS_PER_DISEASE):
        text = make_record(disease, template, i)
        rows.append({
            "id":         f"{disease}_{i:04d}",
            "label":      disease,
            "input_text": text,
        })
    print(f"  Generated {RECORDS_PER_DISEASE:,} records — {disease}")

df = pd.DataFrame(rows)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

out_path = os.path.join(OUTPUT_DIR, "disease_dataset_v5_hq.csv")
df.to_csv(out_path, index=False)
print(f"\n  Saved: {out_path}")
print(f"  Shape: {df.shape}")
print(f"  Diseases: {df['label'].nunique()}")

# Save label map
labels   = sorted(df["label"].unique().tolist())
lmap     = {"labels": labels,
            "label2id": {d:i for i,d in enumerate(labels)},
            "id2label": {str(i):d for i,d in enumerate(labels)}}
lmap_path = os.path.join(OUTPUT_DIR, "label_map_v5.json")
with open(lmap_path, "w") as f:
    json.dump(lmap, f, indent=2)
print(f"  Label map: {lmap_path}")

# Quality check: verify no cross-contamination
print("\n  Quality check — cross-contamination test:")
issues = 0
for disease, template in TEMPLATES.items():
    disease_rows = df[df["label"] == disease]["input_text"].tolist()
    for neg in template.get("negatives", [])[:3]:
        contaminated = sum(1 for t in disease_rows if neg.lower() in t.lower())
        if contaminated > 0:
            print(f"    WARNING: {disease} has {contaminated} records with '{neg}'")
            issues += 1
if issues == 0:
    print("    No cross-contamination detected.")

print("\n" + "=" * 60)
print("DATA GENERATION COMPLETE")
print(f"  Total records: {len(df):,}")
print(f"  Per disease  : {RECORDS_PER_DISEASE:,} (3x previous)")
print(f"  Specificity  : HIGH (pathognomonic phrases included)")
print(f"  Negatives    : Applied (anti-contamination)")
print("=" * 60)
print("\nRun step_accuracy_boost_train.py next.")
