"""FastAPI backend for ClarityMed AI (also serves the static frontend from docs/)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.analyzer import ClarityMedAnalyzer
from src.clinical_kb import SAMPLE_CASES

app = FastAPI(
    title="ClarityMed AI API",
    description="Privacy-first clinical note simplifier, lab interpreter, medication safety guardrail, and ML urgency triage.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer = ClarityMedAnalyzer()


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=15000, description="Clinical note, discharge summary, or lab report text")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_fitted": analyzer.model.is_fitted_}


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    return {
        "model_type": "TF-IDF (1-2 grams) + L2 Multinomial Logistic Regression",
        "metrics": analyzer.model.metrics_,
    }


@app.get("/api/samples")
def samples() -> list[dict[str, str]]:
    return SAMPLE_CASES


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    text = req.text.strip()
    if len(text) < 10:
        raise HTTPException(status_code=422, detail="Please enter at least 10 characters of clinical text.")
    return analyzer.analyze(text)


DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
if DOCS_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DOCS_DIR), html=True), name="frontend")
