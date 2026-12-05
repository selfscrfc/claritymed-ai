# ClarityMed AI — Privacy-First Clinical Note Simplifier & Medication Safety Assistant

**Live Interactive Demo (100% On-Device ML):** [https://selfscrfc.github.io/claritymed-ai/](https://selfscrfc.github.io/claritymed-ai/)

ClarityMed AI translates dense hospital discharge summaries, clinic notes, and laboratory reports into clear plain language, visualizes out-of-range biomarkers, builds an actionable daily medication schedule, flags dangerous drug-drug and drug-lab interactions, and runs an explainable ML clinical urgency triage classifier — **100% locally in the browser or self-hosted FastAPI backend so sensitive patient data never leaves the user's device.**

---

## Problem Statement

Over one-third of adults struggle with health literacy. Patients and family caregivers routinely leave hospitals or clinics with discharge summaries packed with clinical abbreviations (`T2DM`, `HTN`, `CKD`, `PO BID`, `QHS`, `PRN`, `eGFR`, `HbA1c`, `s/p`, `c/o`, `DOE`) and complex lab panels. Misunderstanding dosing instructions, overlooking out-of-range lab markers, or combining prescribed medications with over-the-counter NSAIDs (like ibuprofen with Warfarin or low eGFR) leads directly to preventable adverse drug events and hospital readmissions.

Meanwhile, pasting personal medical records into cloud LLM chatbots raises serious privacy concerns (PHI exposure) and requires paid API keys or reliable internet access.

---

## Solution & Key Features

1. **Plain-Language Clinical Translator & Readability Telemetry**
   - Decodes 110+ medical abbreviations, dosing shorthand, and clinical jargon inline with interactive hover tooltips and a glossary summary.
   - Measures **Flesch-Kincaid Grade Level** before and after simplification.
2. **Explainable On-Device ML Urgency Triage**
   - Trains a **TF-IDF (1–2 grams, sublinear TF) + balanced L2 Multinomial Logistic Regression** model in `scikit-learn` (`src/ml_triage.py`) across 3 triage classes: `ROUTINE`, `PROMPT_FOLLOWUP`, and `URGENT_RED_FLAG`.
   - Exports exact model weights to `docs/model_artifacts.json` (153 KB) for identical zero-backend inference in the browser (`docs/engine.js`) with **token-level linear feature attribution** showing which clinical terms drove the score.
   - Fuses ML probabilities with deterministic clinical safety guardrails so critical lab values or high-risk interactions are never under-triaged.
3. **Interactive Lab Biomarker Range Visualizer**
   - Automatically parses 15+ key biomarkers (`HbA1c`, `eGFR`, `Creatinine`, `Potassium`, `Sodium`, `Glucose`, `LDL`, `HDL`, `Hemoglobin`, `WBC`, `Platelets`, `INR`, `TSH`, `SpO2`, `Troponin`) and renders color-coded position bars against clinical reference ranges with plain-language explanations.
4. **Drug-Drug & Drug-Lab Safety Guardrails**
   - Checks 14 major drug-drug interaction pairs (e.g., *Warfarin + NSAID*, *ACE Inhibitor + Potassium*, *Clopidogrel + Omeprazole*, *Nitroglycerin + Sildenafil*, *SSRI + Tramadol*) and 4 drug-lab guardrails (e.g., *Metformin + eGFR < 45*, *NSAID + eGFR < 60*, *Warfarin + INR > 3.5*).
5. **Daily Medication Schedule Builder & Doctor Visit Prep**
   - Parses prescription frequency codes (`QD`, `BID`, `TID`, `QID`, `QHS`, `PRN`, `AC`, `PC`) into a Morning / Noon / Evening / Bedtime / As-Needed care plan.
   - Auto-generates a tailored **"Questions to Ask Your Doctor"** checklist with one-click copy and printable Patient Care Card view.

---

## Architecture

```
Clinical Note / Lab Report (Raw Text)
                 │
    ┌────────────┼──────────────────────────────┐
    ▼            ▼                              ▼
Clinical NLP   Biomarker & Med NER       Explainable ML Triage
(110+ terms)   (15 labs, 32 drugs)       (TF-IDF 1-2g + LogReg)
    │            │                              │
    ▼            ▼                              ▼
Plain English  Range Bars + Schedule     3-Class Probabilities +
+ FK Grade     + Drug-Drug/Lab Alerts    Feature Attributions
    └────────────┴──────────────┬───────────────┘
                                ▼
              Safety Guardrail Fusion + Care Card
       (Runs identically in FastAPI OR 100% On-Device JS)
```

---

## ML Model Evaluation (5-Fold Stratified Cross-Validation)

Reproducible via `python scripts/train_and_export.py` (metrics logged to `model_metrics.json`):

| Metric | Score |
|---|---|
| Dataset Size | 120 curated synthetic clinical triage notes (40 per class) |
| Feature Space | 1,200 TF-IDF word unigrams & bigrams (`sublinear_tf=True`, L2 norm) |
| **5-Fold CV Accuracy** | **92.50%** |
| **5-Fold CV Macro F1** | **0.9251** |
| **Urgent Red-Flag F1** | **0.9750** (39/40 urgent cases caught, 0 missed as Routine) |
| Prompt Follow-Up F1 | 0.8889 |
| Routine Care F1 | 0.9114 |
| Exported Edge Artifact | `docs/model_artifacts.json` (155 KB — zero server needed) |

---

## Screenshots

![ClarityMed AI — Discharge Summary Simplifier & Safety Alerts](docs/screenshots/01-diabetes-ckd-overview.png)
![ClarityMed AI — Lab Biomarker Range Visualizer & Medication Schedule](docs/screenshots/02-labs-and-schedule.png)
![ClarityMed AI — Urgent Red-Flag ML Triage & Explainability](docs/screenshots/03-urgent-red-flag-triage.png)

---

## Quick Start (Local Backend + Tests)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Train & export the ML triage model + verify 5-fold CV metrics
python scripts/train_and_export.py

# 2. Run unit & ML parity tests (checks sklearn == browser JSON inference)
pytest -v

# 3. Start local FastAPI server + interactive UI
uvicorn src.api:app --reload --port 8000
# Open http://localhost:8000
```

---

## Disclaimer

ClarityMed AI is an **educational health-literacy tool** built for the **ML Empowerment Build Challenge 4.0**. It is not a licensed medical provider, does not offer medical diagnoses, and should never replace professional clinical advice or emergency care.

## License

MIT License — see [LICENSE](LICENSE).
