"""HalluDetect HTTP backend (FastAPI).

Endpoints
---------
GET  /health           -> liveness probe
GET  /taxonomy         -> the category -> survey-bucket mapping
POST /analyze          -> body {code, language?, allow_network?} -> AnalysisResult

Run:
    uvicorn backend.app:app --reload --port 8000
or
    python backend/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

# allow `python backend/app.py` from the repo root without installing the pkg
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from halludetect.engine import analyze_code
from halludetect.schema import AnalysisResult, TAXONOMY
from halludetect import __version__

app = FastAPI(
    title="HalluDetect",
    version=__version__,
    description="Execution-free static detection of hallucinated packages, "
                "symbols and call signatures in LLM-generated Python code.",
)

# The dashboard is a static page that may be opened from file:// or any host,
# so allow all origins. This service holds no secrets and performs no writes.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    code: str = Field(..., description="source code to analyse")
    language: str = Field("python", description="currently only 'python' is verified")
    allow_network: bool = Field(True, description="permit PyPI existence lookups")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/taxonomy")
def taxonomy() -> dict:
    return {k.value: v for k, v in TAXONOMY.items()}


@app.post("/analyze", response_model=AnalysisResult)
def analyze(req: AnalyzeRequest) -> AnalysisResult:
    return analyze_code(req.code, language=req.language,
                        allow_network=req.allow_network)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
