"""Clinical Urgency Triage ML Classifier (TF-IDF + Multinomial Logistic Regression).

Trained on a curated synthetic clinical triage corpus spanning three classes:
  - ROUTINE: stable checkups, controlled chronic care, normal baseline labs
  - PROMPT_FOLLOWUP: abnormal labs, medication review needed, moderate symptoms (24-72h clinician contact)
  - URGENT_RED_FLAG: emergency warning signs requiring immediate urgent/ED evaluation

Uses a deterministic regex tokenizer so the exported JSON weights produce identical
probabilities and per-feature attributions in both Python and browser JavaScript.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

TOKEN_PATTERN = r"[a-zA-Z0-9][a-zA-Z0-9\+\-\/]{1,}"

# Light domain-aware stopwords (keep clinical negations like no, not, without, denies)
CLINICAL_STOPWORDS = [
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "has", "have", "had", "her", "his", "she", "they", "their", "patient", "in",
    "on", "at", "to", "of", "by", "as", "is", "be", "been", "or", "an", "if",
    "into", "over", "after", "before", "during", "past", "days", "weeks", "months",
]

CLASSES = ["ROUTINE", "PROMPT_FOLLOWUP", "URGENT_RED_FLAG"]

# Curated synthetic clinical notes corpus (diverse specialties + negation handling)
TRAINING_DATA: list[tuple[str, str]] = [
    # --- ROUTINE (0) ---
    ("Annual physical visit. Patient feels well, afebrile, normotensive, denies chest pain, SOB, syncope, or edema. Routine follow up in 12 months.", "ROUTINE"),
    ("Well-controlled HTN on Lisinopril 10 mg QD. BP 122/76, HR 68. BMP normal, eGFR 92, K 4.1. Continue current regimen.", "ROUTINE"),
    ("Routine wellness exam. Labs within normal limits: HbA1c 5.3%, LDL 86 mg/dL, TSH 1.8 mIU/L, Hgb 14.1. Healthy diet and exercise.", "ROUTINE"),
    ("Follow up for mild seasonal allergies. Afebrile, lungs clear, SpO2 99%. Denies dyspnea, wheezing, or fever. Refill antihistamine PRN.", "ROUTINE"),
    ("Stable hypothyroidism on Levothyroxine 50 mcg PO QD AC. TSH 2.1 normal. Patient asymptomatic, repeat labs in 6 months.", "ROUTINE"),
    ("Preventive checkup. No complaints. Denies CP, DOE, palpitations, or dizziness. Routine immunizations updated.", "ROUTINE"),
    ("Controlled T2DM on Metformin 500 mg BID. HbA1c improved to 6.1%, eGFR 88, creatinine 0.9. Continue diet and walking.", "ROUTINE"),
    ("Mild GERD well managed with lifestyle modifications. Denies melena, dysphagia, or weight loss. Routine PCP visit in 6 months.", "ROUTINE"),
    ("Normal lipid panel: LDL 91, HDL 58, triglycerides 105. Normotensive, active lifestyle, no new medications needed.", "ROUTINE"),
    ("Post-op routine suture check 2 weeks after minor skin biopsy. Incision clean, dry, intact, no redness or drainage. Healing well.", "ROUTINE"),
    ("Annual eye and foot exam for stable diabetes. No neuropathy, normal sensation, glucose logs at goal. Next visit in 6 months.", "ROUTINE"),
    ("Patient feels great, energy good, sleeping well. Labs: CBC normal, WBC 6.2, platelets 245, hemoglobin 13.8. Routine care.", "ROUTINE"),
    ("Mild tension headache resolved with rest and hydration. Neurologic exam intact, denies vision changes or focal weakness.", "ROUTINE"),
    ("Medication refill visit for stable cholesterol on Atorvastatin 20 mg QHS. No muscle aches, liver enzymes normal.", "ROUTINE"),
    ("Sports clearance physical. Healthy young adult, HR 62, BP 116/72, SpO2 99%, denies syncope or exertional chest pain.", "ROUTINE"),
    ("Stable mild asthma, uses albuterol rarely less than once per month. Lungs clear bilaterally, peak flow normal.", "ROUTINE"),
    ("Routine dental and primary care clearance. Afebrile, stable vitals, normal creatinine 0.8 and potassium 4.0.", "ROUTINE"),
    ("Recovered completely from mild viral URI last week. Cough resolved, appetite normal, back to work.", "ROUTINE"),
    ("Well-controlled blood pressure on Amlodipine 5 mg QD. Home readings average 124/78. No ankle swelling.", "ROUTINE"),
    ("Baseline screening labs completely normal. Fasting glucose 89, HbA1c 5.1%, eGFR 104, sodium 140. Return next year.", "ROUTINE"),
    ("Routine follow-up for stable osteopenia. Taking vitamin D and calcium daily. No fractures or bone pain.", "ROUTINE"),
    ("Stable mild anxiety well managed with therapy. Sleep improving, denies suicidal ideation, routine follow up in 3 months.", "ROUTINE"),
    ("Normal thyroid ultrasound and normal TSH 2.4. Patient asymptomatic, no palpable nodules, annual monitoring only.", "ROUTINE"),
    ("Follow up after completed amoxicillin course for mild sinusitis. Symptoms completely resolved, afebrile.", "ROUTINE"),
    ("Healthy baseline checkup, denies shortness of breath, denies chest pain, denies swelling, labs all normal.", "ROUTINE"),
    ("Controlled hyperlipidemia, LDL dropped to 78 on rosuvastatin. Tolerating medication well without side effects.", "ROUTINE"),
    ("Routine prenatal checkup at 24 weeks, normal blood pressure 114/70, fetal heart tones reassuring, normal glucose screen.", "ROUTINE"),
    ("Mild dry skin improved with moisturizer. No rash, no infection, routine dermatology care.", "ROUTINE"),
    ("Stable benign prostatic hyperplasia on tamsulosin, symptoms mild, denies hematuria or urinary retention.", "ROUTINE"),
    ("Discharge after minor elective outpatient knee arthroscopy. Pain minimal, ambulating with crutches, afebrile, routine orthopedics f/u in 2 weeks.", "ROUTINE"),
    ("Good glycemic control, fasting glucose 94 mg/dL, HbA1c 5.5%, kidney function normal eGFR 95.", "ROUTINE"),
    ("Annual blood work review: hemoglobin 14.5, WBC 5.8, platelets 260, potassium 4.2, sodium 139. All within reference range.", "ROUTINE"),
    ("No acute distress, normal heart rate and rhythm, clear lungs, no peripheral edema, continue routine preventive care.", "ROUTINE"),
    ("Routine medication reconciliation completed. No drug interactions found. Patient understands daily schedule.", "ROUTINE"),
    ("Stable osteoarthritis of right knee managed with physical therapy. Pain mild, no joint redness or warmth.", "ROUTINE"),
    ("Follow-up after minor sprained ankle, swelling resolved, full range of motion restored.", "ROUTINE"),
    ("Routine colon cancer screening normal. No polyps, repeat screening in 10 years.", "ROUTINE"),
    ("Patient denies fever, chills, chest pain, dyspnea, or bleeding. Stable chronic medications, return in 6 months.", "ROUTINE"),
    ("Normal echocardiogram and normal ECG. Occasional benign palpitations resolved after reducing caffeine.", "ROUTINE"),
    ("Stable vitals, normal renal panel, normal liver panel, continue healthy lifestyle and annual checkups.", "ROUTINE"),

    # --- PROMPT_FOLLOWUP (1) ---
    ("Discharge summary: uncontrolled T2DM and HTN with mild CKD. HbA1c 8.6%, eGFR 41 mL/min, creatinine 1.7, potassium 5.4. Follow up with PCP in 1 week for repeat BMP.", "PROMPT_FOLLOWUP"),
    ("Cardiology clinic note: mild DOE and occasional bruising ecchymosis. Hx of AFib. INR 4.2, hemoglobin 10.6, platelets 138. Hold next warfarin dose and repeat INR within 48 hours.", "PROMPT_FOLLOWUP"),
    ("Elevated blood pressure readings at home averaging 156/94 over past two weeks. Needs medication dose adjustment at clinic visit.", "PROMPT_FOLLOWUP"),
    ("Lab review shows HbA1c increased to 8.9% and fasting glucose 198 mg/dL. Schedule diabetes medication titration within 1 week.", "PROMPT_FOLLOWUP"),
    ("Mildly elevated potassium 5.3 mEq/L while taking Lisinopril and potassium supplement. Stop supplement and repeat BMP in 48 hours.", "PROMPT_FOLLOWUP"),
    ("Declining kidney function: eGFR dropped from 62 to 44 mL/min, creatinine rose to 1.8. Review metformin dose and avoid NSAIDs.", "PROMPT_FOLLOWUP"),
    ("New diagnosis of iron-deficiency anemia with hemoglobin 9.8 g/dL and fatigue. Start oral iron and follow up for workup.", "PROMPT_FOLLOWUP"),
    ("Persistent dysuria and urinary frequency for 3 days, mild suprapubic discomfort, afebrile. Likely uncomplicated UTI, needs antibiotic prescription.", "PROMPT_FOLLOWUP"),
    ("High LDL cholesterol 184 mg/dL and elevated triglycerides 310. Recommend starting statin therapy and nutrition counseling.", "PROMPT_FOLLOWUP"),
    ("Patient on clopidogrel and omeprazole for GERD. Significant drug interaction reducing antiplatelet efficacy; contact doctor to switch PPI.", "PROMPT_FOLLOWUP"),
    ("Subtherapeutic warfarin INR 1.4 in patient with AFib. Needs anticoagulation clinic dose adjustment within 24-48 hours.", "PROMPT_FOLLOWUP"),
    ("Elevated TSH 9.6 mIU/L with fatigue and weight gain. Increase levothyroxine dose and recheck thyroid panel in 6 weeks.", "PROMPT_FOLLOWUP"),
    ("Moderate bilateral ankle edema developing over 5 days in patient with CHF, gained 4 lbs, no dyspnea at rest. Call cardiology for diuretic adjustment.", "PROMPT_FOLLOWUP"),
    ("Taking Warfarin 5 mg QHS along with OTC ibuprofen 400 mg for arthritis. High bleeding risk interaction; contact prescriber promptly.", "PROMPT_FOLLOWUP"),
    ("Mildly elevated WBC 13.4 and productive cough for 6 days with low-grade fever 100.4 F. Evaluate for pneumonia or bronchitis at clinic.", "PROMPT_FOLLOWUP"),
    ("Blood glucose frequently dropping to 62 mg/dL before dinner with mild shakiness. Review insulin glargine dosing with clinician.", "PROMPT_FOLLOWUP"),
    ("New skin rash and itching pruritus 3 days after starting amoxicillin. No lip swelling or breathing trouble; contact doctor to change antibiotic.", "PROMPT_FOLLOWUP"),
    ("Elevated liver enzymes ALT 112 and AST 98 on routine statin monitoring. Hold statin and repeat hepatic panel.", "PROMPT_FOLLOWUP"),
    ("Patient taking sertraline and tramadol with mild jitteriness and insomnia. Potential serotonin interaction; schedule medication review.", "PROMPT_FOLLOWUP"),
    ("Persistent heartburn and acid reflux waking patient at night despite antacids. Schedule gastroenterology evaluation.", "PROMPT_FOLLOWUP"),
    ("Mildly low sodium 131 mEq/L on diuretic therapy with mild fatigue. Review furosemide dose and fluid intake with PCP.", "PROMPT_FOLLOWUP"),
    ("Platelet count decreased to 112 K/uL with minor easy bruising. Repeat CBC and review medications within 3 days.", "PROMPT_FOLLOWUP"),
    ("Discharge after uncomplicated cellulitis treated with IV antibiotics. Transitioned to oral cephalexin, PCP wound check in 3 days.", "PROMPT_FOLLOWUP"),
    ("Elevated HbA1c 7.9%, LDL 162, mild microalbuminuria. Needs medication optimization and nephrology risk review.", "PROMPT_FOLLOWUP"),
    ("Orthostatic lightheadedness when standing quickly since doubling lisinopril dose. Check home blood pressure and message doctor.", "PROMPT_FOLLOWUP"),
    ("Hemoglobin 10.2 g/dL and fatigue after recent hospitalization. Repeat CBC in 1 week and discuss iron supplementation.", "PROMPT_FOLLOWUP"),
    ("Worsening knee pain on daily naproxen with history of CKD stage 3 eGFR 48. Stop NSAID and request safer pain plan.", "PROMPT_FOLLOWUP"),
    ("Mildly low potassium 3.2 mEq/L on furosemide 40 mg daily. Experiencing mild leg cramps; contact clinician for potassium replacement.", "PROMPT_FOLLOWUP"),
    ("Supratherapeutic INR 3.8 without active bleeding. Hold one dose of warfarin and recheck INR in 2 days.", "PROMPT_FOLLOWUP"),
    ("Blood pressure 162/96 at clinic, mild headache, no vision changes or chest pain. Adjust antihypertensive and follow up in 1 week.", "PROMPT_FOLLOWUP"),
    ("Recurrent mild wheezing requiring albuterol inhaler 4 times per week. Needs controller inhaler added at next clinic visit.", "PROMPT_FOLLOWUP"),
    ("Elevated creatinine 1.9 mg/dL and eGFR 38 while taking metformin 1000 mg BID. Prompt medication adjustment needed.", "PROMPT_FOLLOWUP"),
    ("Patient taking simvastatin and prescribed clarithromycin for sinus infection. Drug interaction risk for muscle toxicity; call pharmacy/doctor.", "PROMPT_FOLLOWUP"),
    ("Persistent mild numbness paresthesia in both feet over several months with diabetes. Schedule neuropathy evaluation and HbA1c check.", "PROMPT_FOLLOWUP"),
    ("Follow-up needed within 48 hours for abnormal BMP, potassium 5.4, creatinine 1.6, review ACE inhibitor and potassium supplement.", "PROMPT_FOLLOWUP"),
    ("Mild ear pain and low-grade fever for 2 days, no severe symptoms. Book urgent care or primary care visit tomorrow.", "PROMPT_FOLLOWUP"),
    ("Digoxin and amiodarone both listed on discharge medication reconciliation. Promptly verify digoxin dose reduction with cardiologist.", "PROMPT_FOLLOWUP"),
    ("Mild gout flare in big toe with localized swelling and pain. Contact doctor for anti-inflammatory management safe for kidneys.", "PROMPT_FOLLOWUP"),
    ("Uncontrolled fasting blood glucose 225 mg/dL, increased thirst and urination, no vomiting or confusion. Contact endocrinology within 24 hours.", "PROMPT_FOLLOWUP"),
    ("Discharge note: repeat BMP and CBC within 5 days, monitor daily weight, call clinic if weight rises more than 3 lbs.", "PROMPT_FOLLOWUP"),

    # --- URGENT_RED_FLAG (2) ---
    ("Patient c/o acute crushing substernal chest pain radiating to left arm w/ diaphoresis and severe dyspnea at rest. SpO2 88%, troponin 0.42 ng/mL, HR 118. Rule out STEMI, transfer to ED STAT.", "URGENT_RED_FLAG"),
    ("Sudden onset right-sided facial droop, slurred speech aphasia, and arm weakness started 45 minutes ago. Suspected acute CVA stroke — activate emergency services immediately.", "URGENT_RED_FLAG"),
    ("Severe shortness of breath at rest with SpO2 86%, rapid heart rate 132 tachycardia, and sharp pleuritic chest pain. High suspicion for pulmonary embolism PE.", "URGENT_RED_FLAG"),
    ("Passing black tarry stools melena for 24 hours with dizziness, syncope, and hemoglobin dropped to 7.1 g/dL while on warfarin. Acute GI bleeding — go to emergency room immediately.", "URGENT_RED_FLAG"),
    ("Critical hyperkalemia potassium 6.4 mEq/L with peaked T waves on ECG and muscle weakness. Life-threatening arrhythmia risk — immediate ED care required.", "URGENT_RED_FLAG"),
    ("Severe allergic reaction anaphylaxis: rapid tongue and lip swelling, hives, throat tightness, and stridor after taking antibiotic. Call emergency services STAT.", "URGENT_RED_FLAG"),
    ("Acute severe hypoglycemia blood glucose 42 mg/dL with confusion, diaphoresis, and inability to swallow safely. Emergency intervention required.", "URGENT_RED_FLAG"),
    ("Sudden thunderclap worst headache of life with neck stiffness, photophobia, and vomiting. Rule out subarachnoid hemorrhage in emergency department immediately.", "URGENT_RED_FLAG"),
    ("Taking nitroglycerin for chest pain together with sildenafil; severe hypotension BP 78/46 and near-syncope. Call 911 immediately.", "URGENT_RED_FLAG"),
    ("Coughing up bright red blood hemoptysis with severe dyspnea and SpO2 89%. Immediate emergency evaluation required.", "URGENT_RED_FLAG"),
    ("Uncontrolled severe chest tightness with jaw pain, nausea, and cold sweats diaphoresis. Possible acute myocardial infarction MI, go to ED now.", "URGENT_RED_FLAG"),
    ("Critical hyponatremia sodium 119 mEq/L with acute confusion, lethargy, and seizure activity. Immediate emergency hospitalization required.", "URGENT_RED_FLAG"),
    ("Severe diabetic ketoacidosis symptoms: blood glucose 460 mg/dL, persistent vomiting, rapid deep breathing, abdominal pain, and confusion. Go to ER immediately.", "URGENT_RED_FLAG"),
    ("Unilateral sudden leg swelling, calf pain, and acute shortness of breath with tachycardia. Concern for DVT progressing to pulmonary embolism.", "URGENT_RED_FLAG"),
    ("Fainting episode syncope with palpitations and heart rate 34 bpm severe bradycardia. Immediate emergency cardiac evaluation needed.", "URGENT_RED_FLAG"),
    ("High fever 103.8 F with shaking chills, confusion, low blood pressure 84/52, and WBC 22.5. Possible sepsis — emergency department STAT.", "URGENT_RED_FLAG"),
    ("Critical INR 6.8 with active nosebleed lasting over 30 minutes and blood in urine hematuria. Urgent reversal in emergency room needed.", "URGENT_RED_FLAG"),
    ("Sudden loss of vision in one eye with severe unilateral weakness and trouble speaking. Possible stroke or TIA emergency.", "URGENT_RED_FLAG"),
    ("Severe orthopnea unable to lie flat, pink frothy sputum, SpO2 87%, acute decompensated heart failure pulmonary edema. Emergency care now.", "URGENT_RED_FLAG"),
    ("Elevated troponin 0.65 ng/mL with ongoing angina chest pressure at rest. Acute coronary syndrome NSTEMI — immediate hospital admission.", "URGENT_RED_FLAG"),
    ("Severe abdominal pain with rigid abdomen, high fever, and persistent vomiting. Possible acute surgical emergency.", "URGENT_RED_FLAG"),
    ("Critical thrombocytopenia platelets 28 K/uL with spontaneous bleeding gums and widespread bruising. Immediate hematology/ED assessment.", "URGENT_RED_FLAG"),
    ("Blood pressure 214/126 hypertensive emergency with severe headache, blurred vision, and chest pain. Go to emergency department immediately.", "URGENT_RED_FLAG"),
    ("Sudden severe tearing chest pain radiating to upper back. Rule out aortic dissection STAT.", "URGENT_RED_FLAG"),
    ("Severe asthma attack unresponsive to rescue albuterol inhaler, speaking in single words, SpO2 88%. Emergency treatment needed now.", "URGENT_RED_FLAG"),
    ("Acute kidney injury AKI with creatinine 4.8 mg/dL, eGFR 11, no urine output for 18 hours, and potassium 6.1. Emergency evaluation STAT.", "URGENT_RED_FLAG"),
    ("Vomiting blood hematemesis and feeling faint with tachycardia HR 128. Acute upper GI hemorrhage — emergency room immediately.", "URGENT_RED_FLAG"),
    ("New-onset generalized seizure lasting more than 5 minutes with post-ictal confusion. Call emergency services immediately.", "URGENT_RED_FLAG"),
    ("Severe head trauma after fall while taking apixaban blood thinner, followed by vomiting and drowsiness. Urgent CT head in ED.", "URGENT_RED_FLAG"),
    ("Critical hemoglobin 6.4 g/dL with chest discomfort and extreme shortness of breath on minimal movement. Urgent transfusion evaluation.", "URGENT_RED_FLAG"),
    ("Severe serotonin syndrome signs: high fever, agitation, muscle rigidity, rapid heart rate 136 after combining sertraline and tramadol.", "URGENT_RED_FLAG"),
    ("Acute severe flank pain with fever 103 F, chills, and hypotension. Possible obstructing kidney stone with sepsis — go to ED.", "URGENT_RED_FLAG"),
    ("Sudden painful cold pale leg without palpable pulse. Acute limb ischemia — emergency vascular evaluation STAT.", "URGENT_RED_FLAG"),
    ("Severe confusion, slurred speech, SpO2 85%, bluish lips cyanosis. Immediate emergency medical response required.", "URGENT_RED_FLAG"),
    ("Substernal chest pain waking patient from sleep, radiating to left shoulder with diaphoresis and nausea. Transfer to ED immediately.", "URGENT_RED_FLAG"),
    ("Active heavy bleeding that will not stop after minor cut while on warfarin and aspirin, feeling lightheaded and faint.", "URGENT_RED_FLAG"),
    ("Blood oxygen saturation dropped to 84% with rapid shallow breathing and extreme fatigue. Seek emergency care right away.", "URGENT_RED_FLAG"),
    ("Potassium 6.2 mEq/L, troponin 0.35 ng/mL, severe dyspnea and chest pressure. Immediate emergency intervention required.", "URGENT_RED_FLAG"),
    ("Sudden weakness on left side of body, facial asymmetry, and difficulty speaking. Call emergency services immediately for stroke care.", "URGENT_RED_FLAG"),
    ("Unresponsive or fainting syncope with severe chest pain and sweating. Emergency department STAT.", "URGENT_RED_FLAG"),
]


class ClinicalTriageModel:
    """Explainable TF-IDF + Multinomial Logistic Regression triage classifier."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=TOKEN_PATTERN,
            stop_words=CLINICAL_STOPWORDS,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=1200,
            norm="l2",
        )
        self.classifier = LogisticRegression(
            C=2.5,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        self.classes_: list[str] = list(CLASSES)
        self.metrics_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    def fit_and_evaluate(self, data: list[tuple[str, str]] | None = None) -> dict[str, Any]:
        dataset = data or TRAINING_DATA
        texts = [t for t, _ in dataset]
        y = np.array([CLASSES.index(label) for _, label in dataset])

        # 5-fold Stratified Cross-Validation
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_preds = np.zeros_like(y)
        for train_idx, val_idx in skf.split(texts, y):
            vec = TfidfVectorizer(
                lowercase=True,
                token_pattern=TOKEN_PATTERN,
                stop_words=CLINICAL_STOPWORDS,
                ngram_range=(1, 2),
                sublinear_tf=True,
                max_features=1200,
                norm="l2",
            )
            clf = LogisticRegression(
                C=2.5,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )
            X_tr = vec.fit_transform([texts[i] for i in train_idx])
            X_va = vec.transform([texts[i] for i in val_idx])
            clf.fit(X_tr, y[train_idx])
            oof_preds[val_idx] = clf.predict(X_va)

        acc = float(accuracy_score(y, oof_preds))
        macro_f1 = float(f1_score(y, oof_preds, average="macro"))
        cm = confusion_matrix(y, oof_preds).tolist()
        report = classification_report(
            y, oof_preds, target_names=CLASSES, output_dict=True, zero_division=0
        )

        # Fit final model on full training corpus
        X_full = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X_full, y)
        self.is_fitted_ = True

        self.metrics_ = {
            "dataset_size": len(dataset),
            "cv_folds": 5,
            "vocab_size": len(self.vectorizer.vocabulary_),
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "per_class_f1": {
                cls: round(float(report[cls]["f1-score"]), 4) for cls in CLASSES
            },
            "confusion_matrix": cm,
            "classes": CLASSES,
        }
        return self.metrics_

    def predict_with_explanation(self, text: str, top_k: int = 6) -> dict[str, Any]:
        if not self.is_fitted_:
            self.fit_and_evaluate()

        X = self.vectorizer.transform([text])
        probs = self.classifier.predict_proba(X)[0]
        pred_idx = int(np.argmax(probs))
        pred_label = CLASSES[pred_idx]

        # Exact linear feature attributions for the predicted class
        feature_names = self.vectorizer.get_feature_names_out()
        weights = self.classifier.coef_[pred_idx]
        row = X.tocoo()
        contributions = []
        for col, val in zip(row.col, row.data):
            contrib = float(val * weights[col])
            contributions.append((str(feature_names[col]), contrib))

        contributions.sort(key=lambda item: item[1], reverse=True)
        top_signals = [
            {"term": term, "weight": round(score, 4)}
            for term, score in contributions[:top_k]
            if score > 0.01
        ]

        return {
            "predicted_class": pred_label,
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": {
                cls: round(float(probs[i]), 4) for i, cls in enumerate(CLASSES)
            },
            "top_signals": top_signals,
        }

    def export_weights(self) -> dict[str, Any]:
        if not self.is_fitted_:
            self.fit_and_evaluate()

        vocab = {k: int(v) for k, v in self.vectorizer.vocabulary_.items()}
        idf = [round(float(x), 6) for x in self.vectorizer.idf_]
        coef = [
            [round(float(w), 6) for w in row]
            for row in self.classifier.coef_
        ]
        intercept = [round(float(b), 6) for b in self.classifier.intercept_]

        return {
            "model_type": "tfidf_multinomial_logreg",
            "token_pattern": TOKEN_PATTERN,
            "stop_words": CLINICAL_STOPWORDS,
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "classes": CLASSES,
            "vocabulary": vocab,
            "idf": idf,
            "coef": coef,
            "intercept": intercept,
            "metrics": self.metrics_,
        }


def save_artifacts(output_path: Path, clinical_kb_payload: dict[str, Any]) -> dict[str, Any]:
    """Train triage model and save full JSON artifact (model weights + KB) for edge inference."""
    model = ClinicalTriageModel()
    metrics = model.fit_and_evaluate()
    payload = {
        "version": "1.0.0",
        "triage_model": model.export_weights(),
        "clinical_kb": clinical_kb_payload,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def predict_from_exported_weights(text: str, model_json: dict[str, Any], top_k: int = 6) -> dict[str, Any]:
    """Pure-Python inference directly from exported JSON weights (mirrors docs/engine.js)."""
    stop_set = set(model_json.get("stop_words", []))
    raw_tokens = re.findall(model_json["token_pattern"], text.lower())
    tokens = [t for t in raw_tokens if t not in stop_set]
    ngrams = list(tokens)
    for i in range(len(tokens) - 1):
        ngrams.append(f"{tokens[i]} {tokens[i + 1]}")

    vocab: dict[str, int] = model_json["vocabulary"]
    idf: list[float] = model_json["idf"]
    counts: dict[int, int] = {}
    for g in ngrams:
        idx = vocab.get(g)
        if idx is not None:
            counts[idx] = counts.get(idx, 0) + 1

    tfidf: dict[int, float] = {}
    norm_sq = 0.0
    for idx, cnt in counts.items():
        val = (1.0 + math.log(cnt)) * idf[idx]
        tfidf[idx] = val
        norm_sq += val * val

    norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
    for idx in tfidf:
        tfidf[idx] /= norm

    classes: list[str] = model_json["classes"]
    coef: list[list[float]] = model_json["coef"]
    intercept: list[float] = model_json["intercept"]

    logits = []
    for c_idx in range(len(classes)):
        s = intercept[c_idx]
        row_w = coef[c_idx]
        for idx, val in tfidf.items():
            s += val * row_w[idx]
        logits.append(s)

    max_l = max(logits)
    exps = [math.exp(l - max_l) for l in logits]
    sum_e = sum(exps)
    probs = [e / sum_e for e in exps]

    pred_idx = max(range(len(classes)), key=lambda i: probs[i])
    inv_vocab = {v: k for k, v in vocab.items()}
    contribs = [
        (inv_vocab[idx], val * coef[pred_idx][idx])
        for idx, val in tfidf.items()
    ]
    contribs.sort(key=lambda item: item[1], reverse=True)
    top_signals = [
        {"term": term, "weight": round(score, 4)}
        for term, score in contribs[:top_k]
        if score > 0.01
    ]

    return {
        "predicted_class": classes[pred_idx],
        "confidence": round(probs[pred_idx], 4),
        "probabilities": {cls: round(probs[i], 4) for i, cls in enumerate(classes)},
        "top_signals": top_signals,
    }
