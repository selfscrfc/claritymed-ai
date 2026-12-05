"""Train the ClarityMed AI clinical urgency triage model, report 5-fold CV metrics,
and export weights + clinical knowledge base to docs/model_artifacts.json for zero-backend browser inference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.clinical_kb import (
    CLINICAL_GLOSSARY,
    DOSAGE_SCHEDULES,
    DRUG_INTERACTIONS,
    DRUG_LAB_ALERTS,
    LAB_DEFINITIONS,
    MEDICATION_CATALOG,
    SAMPLE_CASES,
)
from src.ml_triage import save_artifacts


def main() -> None:
    kb_payload = {
        "glossary": CLINICAL_GLOSSARY,
        "labs": LAB_DEFINITIONS,
        "medications": MEDICATION_CATALOG,
        "drug_interactions": DRUG_INTERACTIONS,
        "drug_lab_alerts": DRUG_LAB_ALERTS,
        "dosage_schedules": DOSAGE_SCHEDULES,
        "sample_cases": SAMPLE_CASES,
    }
    out_path = ROOT / "docs" / "model_artifacts.json"
    metrics = save_artifacts(out_path, kb_payload)

    metrics_path = ROOT / "model_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== ClarityMed AI Triage Model Evaluation (5-Fold Stratified CV) ===")
    print(f"Dataset size : {metrics['dataset_size']} clinical notes")
    print(f"Vocab size   : {metrics['vocab_size']} TF-IDF features (1-2 grams)")
    print(f"Accuracy     : {metrics['accuracy']:.4f}")
    print(f"Macro F1     : {metrics['macro_f1']:.4f}")
    print("Per-class F1 :", metrics["per_class_f1"])
    print("Confusion Matrix (rows=true, cols=pred):")
    for cls, row in zip(metrics["classes"], metrics["confusion_matrix"]):
        print(f"  {cls:16s}: {row}")
    print(f"\nExported edge ML artifact -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
