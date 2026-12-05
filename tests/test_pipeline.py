"""End-to-end unit and ML evaluation tests for ClarityMed AI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.analyzer import ClarityMedAnalyzer, flesch_kincaid_grade
from src.api import app
from src.clinical_kb import SAMPLE_CASES
from src.ml_triage import ClinicalTriageModel, predict_from_exported_weights

ROOT = Path(__file__).resolve().parent.parent


def test_ml_model_cv_quality():
    model = ClinicalTriageModel()
    metrics = model.fit_and_evaluate()
    assert metrics["dataset_size"] >= 100
    assert metrics["accuracy"] >= 0.85, f"Low CV accuracy: {metrics['accuracy']}"
    assert metrics["macro_f1"] >= 0.85, f"Low macro F1: {metrics['macro_f1']}"


def test_exported_weights_match_sklearn():
    model = ClinicalTriageModel()
    model.fit_and_evaluate()
    exported = model.export_weights()

    for case in SAMPLE_CASES:
        p_sk = model.predict_with_explanation(case["text"])
        p_js_mirror = predict_from_exported_weights(case["text"], exported)
        assert p_sk["predicted_class"] == p_js_mirror["predicted_class"]
        for cls in exported["classes"]:
            assert abs(p_sk["probabilities"][cls] - p_js_mirror["probabilities"][cls]) < 1e-3


def test_diabetes_ckd_case_analysis():
    analyzer = ClarityMedAnalyzer()
    text = SAMPLE_CASES[0]["text"]
    res = analyzer.analyze(text)

    # Jargon translated
    assert res["readability"]["jargon_translated_count"] >= 8
    assert "type 2 diabetes" in res["simplified_text"].lower()
    assert "chronic kidney disease" in res["simplified_text"].lower()
    assert "twice daily" in res["simplified_text"].lower()

    # Labs extracted with accurate statuses
    lab_by_id = {l["id"]: l for l in res["labs"]}
    assert lab_by_id["hba1c"]["value"] == 8.6
    assert lab_by_id["hba1c"]["status"] == "HIGH"
    assert lab_by_id["egfr"]["value"] == 41.0
    assert lab_by_id["egfr"]["status"] == "LOW"
    assert lab_by_id["potassium"]["value"] == 5.4
    assert lab_by_id["potassium"]["status"] == "HIGH"

    # Interactions detected (Metformin + low eGFR, Lisinopril + Potassium, Ibuprofen + low eGFR)
    titles = " | ".join(a["title"] for a in res["interactions"])
    assert "Metformin" in titles
    assert "Potassium" in titles
    assert "NSAID" in titles

    # Triage should NOT be routine
    assert res["triage"]["level"] in ("PROMPT_FOLLOWUP", "URGENT_RED_FLAG")
    assert len(res["doctor_questions"]) >= 3


def test_urgent_cardiac_red_flags():
    analyzer = ClarityMedAnalyzer()
    text = SAMPLE_CASES[2]["text"]
    res = analyzer.analyze(text)

    assert res["triage"]["level"] == "URGENT_RED_FLAG"
    assert res["triage"]["ml_prediction"]["probabilities"]["URGENT_RED_FLAG"] > 0.5
    # Nitroglycerin + Sildenafil high alert
    assert any("Nitroglycerin" in a["title"] for a in res["interactions"])
    # Critical SpO2 & Troponin
    lab_by_id = {l["id"]: l for l in res["labs"]}
    assert lab_by_id["spo2"]["status"] == "CRITICAL"
    assert lab_by_id["troponin"]["status"] == "CRITICAL"


def test_routine_healthy_baseline():
    analyzer = ClarityMedAnalyzer()
    text = SAMPLE_CASES[3]["text"]
    res = analyzer.analyze(text)

    assert res["triage"]["level"] == "ROUTINE"
    assert len(res["interactions"]) == 0
    assert all(l["status"] == "NORMAL" for l in res["labs"])


def test_fastapi_endpoints():
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_info = client.get("/api/model-info")
    assert r_info.status_code == 200
    assert r_info.json()["metrics"]["macro_f1"] >= 0.85

    r_analyze = client.post("/api/analyze", json={"text": SAMPLE_CASES[1]["text"]})
    assert r_analyze.status_code == 200
    body = r_analyze.json()
    assert any("Warfarin" in a["title"] for a in body["interactions"])


def test_exported_artifact_exists():
    artifact = ROOT / "docs" / "model_artifacts.json"
    assert artifact.exists()
    data = json.loads(artifact.read_text(encoding="utf-8"))
    assert "triage_model" in data
    assert "clinical_kb" in data
    assert len(data["triage_model"]["vocabulary"]) > 200
