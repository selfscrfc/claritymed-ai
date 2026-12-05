"""End-to-end clinical note analysis pipeline for ClarityMed AI."""

from __future__ import annotations

import os
import re
from typing import Any

from src.clinical_kb import (
    CLINICAL_GLOSSARY,
    DOSAGE_SCHEDULES,
    DRUG_INTERACTIONS,
    DRUG_LAB_ALERTS,
    LAB_DEFINITIONS,
    MEDICATION_CATALOG,
)
from src.ml_triage import ClinicalTriageModel


def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def flesch_kincaid_grade(text: str) -> float:
    sentences = [s.strip() for s in re.split(r"[.!?;\n]+", text) if s.strip()]
    words = re.findall(r"[a-zA-Z]+", text)
    if not sentences or not words:
        return 0.0
    syllables = sum(count_syllables(w) for w in words)
    grade = 0.39 * (len(words) / len(sentences)) + 11.8 * (syllables / len(words)) - 15.59
    return round(max(1.0, min(18.0, grade)), 1)


def simplify_clinical_text(text: str) -> tuple[str, list[dict[str, str]]]:
    """Replace clinical abbreviations & jargon with plain English and return matched glossary."""
    simplified = text
    matched: list[dict[str, str]] = []
    seen_terms: set[str] = set()

    # Sort longest terms first to prevent partial overrides
    sorted_terms = sorted(CLINICAL_GLOSSARY.keys(), key=len, reverse=True)
    for term in sorted_terms:
        meta = CLINICAL_GLOSSARY[term]
        # Case-sensitive for short uppercase abbreviations (e.g. MI, PE, ED, ER, CP, HA, DM, AC, PC)
        is_short_upper = term.isupper() and len(term) <= 4
        flags = 0 if is_short_upper else re.IGNORECASE
        if "/" in term:
            pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", flags)
        else:
            pattern = re.compile(r"\b" + re.escape(term) + r"\b", flags)

        if pattern.search(simplified):
            if term.lower() not in seen_terms:
                seen_terms.add(term.lower())
                matched.append({
                    "term": term,
                    "plain": meta["plain"],
                    "category": meta["category"],
                })
            simplified = pattern.sub(meta["plain"], simplified)

    # Clean up spacing
    simplified = re.sub(r"\s{2,}", " ", simplified).strip()
    return simplified, matched


def extract_labs(text: str) -> list[dict[str, Any]]:
    """Extract numeric lab biomarkers and evaluate against clinical reference ranges."""
    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for lab in LAB_DEFINITIONS:
        if lab["id"] in seen_ids:
            continue
        for alias in sorted(lab["aliases"], key=len, reverse=True):
            # Match alias followed by optional punctuation/colon/is and numeric value
            escaped = re.escape(alias)
            # Prevent matching 'cr' inside words or 'k+' wrongly
            pattern = re.compile(
                r"(?<!\w)" + escaped + r"(?!\w)\s*(?:[:=\-]|is|of|at|was)?\s*(\d+(?:\.\d+)?)",
                re.IGNORECASE,
            )
            m = pattern.search(text)
            if not m:
                continue
            val = float(m.group(1))
            # Sanity check against scale bounds (avoid matching dates or unrelated numbers)
            if val < lab["scale_min"] * 0.25 or val > lab["scale_max"] * 3.0:
                continue

            status = "NORMAL"
            note = "Within typical reference range."
            crit_low = lab.get("critical_low")
            crit_high = lab.get("critical_high")
            border_high = lab.get("borderline_high")

            if crit_low is not None and val <= crit_low:
                status = "CRITICAL"
                note = lab.get("low_note", "Critically low value.")
            elif crit_high is not None and val >= crit_high:
                status = "CRITICAL"
                note = lab.get("high_note", "Critically high value.")
            elif val < lab["low"]:
                status = "LOW"
                note = lab.get("low_note", "Below normal reference range.")
            elif border_high is not None and lab["high"] < val <= border_high:
                status = "BORDERLINE"
                note = lab.get("high_note", "Slightly above normal range.")
            elif val > lab["high"]:
                status = "HIGH"
                note = lab.get("high_note", "Above normal reference range.")

            s_min, s_max = lab["scale_min"], lab["scale_max"]
            pct = max(2.0, min(98.0, ((val - s_min) / (s_max - s_min)) * 100.0))
            low_pct = max(0.0, min(100.0, ((lab["low"] - s_min) / (s_max - s_min)) * 100.0))
            high_pct = max(0.0, min(100.0, ((lab["high"] - s_min) / (s_max - s_min)) * 100.0))

            results.append({
                "id": lab["id"],
                "name": lab["name"],
                "value": val,
                "unit": lab["unit"],
                "reference_range": f"{lab['low']}–{lab['high']} {lab['unit']}",
                "status": status,
                "what_it_measures": lab["what_it_measures"],
                "interpretation": note,
                "position_pct": round(pct, 1),
                "normal_start_pct": round(low_pct, 1),
                "normal_end_pct": round(high_pct, 1),
            })
            seen_ids.add(lab["id"])
            break

    # Sort critical/abnormal first
    order = {"CRITICAL": 0, "HIGH": 1, "LOW": 2, "BORDERLINE": 3, "NORMAL": 4}
    results.sort(key=lambda r: order.get(r["status"], 5))
    return results


def extract_medications(text: str) -> list[dict[str, Any]]:
    """Extract medications, doses, and daily schedule slots."""
    meds: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for med in MEDICATION_CATALOG:
        if med["name"] in seen_names:
            continue
        for alias in sorted(med["aliases"], key=len, reverse=True):
            pattern = re.compile(r"\b" + re.escape(alias) + r"\b", re.IGNORECASE)
            m = pattern.search(text)
            if not m:
                continue

            # Inspect local context window (up to 65 chars after medication mention)
            window = text[m.start(): min(len(text), m.end() + 65)]
            # Stop window at sentence boundary or comma followed by another drug
            window = re.split(r"[,.;\n]", window)[0]

            dose_m = re.search(r"(\d+(?:\.\d+)?\s*(?:mg|mcg|mEq|units|g|mL))", window, re.IGNORECASE)
            dose = dose_m.group(1) if dose_m else "As prescribed"

            schedule_label = "Check label / confirm with doctor"
            slots = ["Check Label"]
            for code in sorted(DOSAGE_SCHEDULES.keys(), key=len, reverse=True):
                if re.search(r"\b" + re.escape(code) + r"\b", window, re.IGNORECASE):
                    schedule_label = DOSAGE_SCHEDULES[code]["label"]
                    slots = list(DOSAGE_SCHEDULES[code]["slots"])
                    break

            if re.search(r"\bPRN\b|as needed", window, re.IGNORECASE) and "As Needed" not in slots:
                schedule_label = f"{schedule_label} (as needed)" if schedule_label != "As needed" else "As needed"
                slots = ["As Needed"]

            meal_note = ""
            if re.search(r"\bAC\b|before meals", window, re.IGNORECASE):
                meal_note = "Take before meals"
            elif re.search(r"\bPC\b|with food|after meals", window, re.IGNORECASE):
                meal_note = "Take with or after food"

            meds.append({
                "name": med["name"],
                "drug_class": med["drug_class"],
                "purpose": med["purpose"],
                "dose": dose,
                "schedule": schedule_label,
                "slots": slots,
                "meal_note": meal_note,
            })
            seen_names.add(med["name"])
            break

    return meds


def detect_interactions(
    meds: list[dict[str, Any]], labs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Detect clinically significant Drug-Drug and Drug-Lab interactions."""
    alerts: list[dict[str, Any]] = []
    class_to_meds: dict[str, list[str]] = {}
    for m in meds:
        class_to_meds.setdefault(m["drug_class"], []).append(m["name"])

    # Drug-Drug interactions
    for rule in DRUG_INTERACTIONS:
        c1, c2 = rule["classes"]
        if c1 in class_to_meds and c2 in class_to_meds:
            involved = sorted(set(class_to_meds[c1] + class_to_meds[c2]))
            alerts.append({
                "type": "DRUG_DRUG",
                "severity": rule["severity"],
                "title": rule["title"],
                "involved": involved,
                "explanation": rule["explanation"],
                "action": rule["action"],
            })

    # Drug-Lab guardrails
    lab_map = {l["id"]: l for l in labs}
    for rule in DRUG_LAB_ALERTS:
        if rule["drug_class"] in class_to_meds and rule["lab_id"] in lab_map:
            lab = lab_map[rule["lab_id"]]
            val = lab["value"]
            triggered = (rule["condition"] == "lt" and val < rule["threshold"]) or (
                rule["condition"] == "gt" and val > rule["threshold"]
            )
            if triggered:
                alerts.append({
                    "type": "DRUG_LAB",
                    "severity": rule["severity"],
                    "title": rule["title"],
                    "involved": class_to_meds[rule["drug_class"]] + [f"{lab['name']} ({val} {lab['unit']})"],
                    "explanation": rule["explanation"],
                    "action": rule["action"],
                })

    alerts.sort(key=lambda a: 0 if a["severity"] == "HIGH" else 1)
    return alerts


def build_doctor_questions(
    labs: list[dict[str, Any]],
    meds: list[dict[str, Any]],
    interactions: list[dict[str, Any]],
    triage_level: str,
) -> list[str]:
    """Generate personalized, plain-language questions for the patient's follow-up visit."""
    questions: list[str] = []

    for alert in interactions[:3]:
        pair = " and ".join(alert["involved"][:2])
        questions.append(
            f"My medication list includes {pair} ({alert['title']}). Should any dose be adjusted or switched to a safer alternative?"
        )

    for lab in labs:
        if lab["status"] in ("CRITICAL", "HIGH", "LOW"):
            questions.append(
                f"My {lab['name']} is {lab['value']} {lab['unit']} ({lab['status'].lower()}, normal {lab['reference_range']}). What target should we aim for and when should we retest it?"
            )

    if meds and not any("side effects" in q for q in questions):
        questions.append(
            "Which side effects from my current medications mean I should call your office right away vs. monitor at home?"
        )

    if triage_level == "URGENT_RED_FLAG":
        questions.insert(
            0,
            "My note contains high-urgency warning signs — should I go to the Emergency Department right now?",
        )
    elif triage_level == "PROMPT_FOLLOWUP":
        questions.append(
            "How soon should I schedule my follow-up visit and repeat lab work, and what symptoms mean I should seek care sooner?"
        )
    else:
        questions.append(
            "Are there any lifestyle habits or preventive screenings I should focus on before my next routine checkup?"
        )

    return questions[:6]


class ClarityMedAnalyzer:
    """Main analyzer combining ML triage, clinical NER, lab visualizer, and drug safety."""

    def __init__(self, model: ClinicalTriageModel | None = None) -> None:
        self.model = model or ClinicalTriageModel()
        if not self.model.is_fitted_:
            self.model.fit_and_evaluate()

    def analyze(self, text: str) -> dict[str, Any]:
        cleaned = text.strip()
        grade_before = flesch_kincaid_grade(cleaned)
        simplified_text, glossary = simplify_clinical_text(cleaned)
        grade_after = flesch_kincaid_grade(simplified_text)

        labs = extract_labs(cleaned)
        meds = extract_medications(cleaned)
        interactions = detect_interactions(meds, labs)
        ml_pred = self.model.predict_with_explanation(cleaned)

        # Safety guardrail fusion: never under-triage when critical labs or emergency interactions exist
        final_level = ml_pred["predicted_class"]
        safety_override_reason = None
        has_critical_lab = any(l["status"] == "CRITICAL" for l in labs)
        has_high_interaction = any(a["severity"] == "HIGH" for a in interactions)
        has_abnormal_lab = any(l["status"] in ("HIGH", "LOW") for l in labs)

        if has_critical_lab and final_level == "ROUTINE":
            final_level = "PROMPT_FOLLOWUP"
            safety_override_reason = "Escalated due to critical laboratory value."
        elif (has_high_interaction or has_abnormal_lab) and final_level == "ROUTINE":
            final_level = "PROMPT_FOLLOWUP"
            safety_override_reason = "Escalated due to medication safety alert or abnormal lab result."

        triage_guidance = {
            "ROUTINE": {
                "badge": "Routine Care",
                "headline": "No emergency red flags detected — stay on track with routine care.",
                "action": "Keep following your care plan and bring any questions to your next scheduled visit.",
            },
            "PROMPT_FOLLOWUP": {
                "badge": "Prompt Follow-Up (24–72h)",
                "headline": "Abnormal labs or medication safety items need clinician review soon.",
                "action": "Contact your doctor or clinic within 24–72 hours to review lab results, doses, and flagged interactions.",
            },
            "URGENT_RED_FLAG": {
                "badge": "Urgent Red Flags Detected",
                "headline": "High-risk clinical warning signs detected in this note.",
                "action": "If you or the patient are actively experiencing these symptoms, seek urgent or emergency medical care immediately.",
            },
        }[final_level]

        questions = build_doctor_questions(labs, meds, interactions, final_level)

        # Daily medication schedule buckets
        schedule_buckets: dict[str, list[dict[str, str]]] = {
            "Morning": [],
            "Noon": [],
            "Evening": [],
            "Bedtime": [],
            "As Needed": [],
            "Check Label": [],
        }
        for med in meds:
            for slot in med["slots"]:
                schedule_buckets.setdefault(slot, []).append({
                    "name": med["name"],
                    "dose": med["dose"],
                    "purpose": med["purpose"],
                    "meal_note": med["meal_note"],
                })

        return {
            "original_text": cleaned,
            "simplified_text": simplified_text,
            "readability": {
                "grade_before": grade_before,
                "grade_after": grade_after,
                "jargon_translated_count": len(glossary),
            },
            "glossary": glossary,
            "labs": labs,
            "medications": meds,
            "schedule": schedule_buckets,
            "interactions": interactions,
            "triage": {
                "level": final_level,
                "badge": triage_guidance["badge"],
                "headline": triage_guidance["headline"],
                "action": triage_guidance["action"],
                "safety_override_reason": safety_override_reason,
                "ml_prediction": ml_pred,
            },
            "doctor_questions": questions,
            "llm_configured": bool(os.getenv("OPENAI_API_KEY") or os.getenv("OLLAMA_HOST")),
            "disclaimer": (
                "ClarityMed AI is an educational health-literacy assistant, not a licensed medical provider. "
                "Always confirm medication changes and urgent symptoms with a qualified healthcare professional."
            ),
        }
