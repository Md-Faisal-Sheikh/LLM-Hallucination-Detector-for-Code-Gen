"""Data models for HalluDetect findings.

Everything the engine emits is a `Finding`. Findings are grouped into an
`AnalysisResult` together with summary counts and an aggregate score.

Design note: we separate *verified hallucinations* (we have positive evidence a
symbol does not exist) from *unverified* usages (we could not resolve the
oracle, e.g. an uninstalled third-party package). The engine NEVER raises a
hallucination flag from absence of evidence -- that is the precision-first
contract. Unverified usages are reported in a separate, non-alarming channel.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class Category(str, Enum):
    HALLUCINATED_PACKAGE = "hallucinated_package"   # import of a dist that is not on PyPI / stdlib
    HALLUCINATED_SYMBOL = "hallucinated_symbol"     # attribute/member that does not exist on a real parent
    INVALID_SIGNATURE = "invalid_signature"         # call with unknown kwarg / too many positional args
    SYNTAX_ERROR = "syntax_error"                    # code does not parse at all
    UNVERIFIED = "unverified"                         # could not resolve oracle; reported, never counted as halluc.


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


# Map the engine's categories onto the buckets of Lee et al. (arXiv:2504.20799)
# so results line up with the survey taxonomy in any paper write-up.
TAXONOMY = {
    Category.HALLUCINATED_PACKAGE: "Knowledge: dependency / package fabrication",
    Category.HALLUCINATED_SYMBOL: "Knowledge: invalid reference (undefined program element)",
    Category.INVALID_SIGNATURE: "Knowledge: API knowledge conflict (signature misuse)",
    Category.SYNTAX_ERROR: "Syntactic: syntax violation",
    Category.UNVERIFIED: "(not a hallucination; oracle unavailable)",
}


class Finding(BaseModel):
    category: Category
    severity: Severity
    message: str
    symbol: str                                  # the offending dotted name, e.g. "pandas.read_jsonl"
    line: int = 0
    col: int = 0
    end_line: int = 0
    end_col: int = 0
    suggestions: List[str] = Field(default_factory=list)   # near-miss real symbols
    evidence: str = ""                            # how we know (e.g. "PyPI 404 for 'quantumflux'")
    taxonomy: str = ""

    def model_post_init(self, __context) -> None:  # type: ignore[override]
        if not self.taxonomy:
            self.taxonomy = TAXONOMY.get(self.category, "")


class AnalysisResult(BaseModel):
    language: str = "python"
    findings: List[Finding] = Field(default_factory=list)
    # aggregate risk in [0, 1]; only verified-hallucination categories contribute
    hallucination_score: float = 0.0
    summary: dict = Field(default_factory=dict)
    parsed_ok: bool = True

    @property
    def hallucinations(self) -> List[Finding]:
        return [f for f in self.findings if f.category != Category.UNVERIFIED]
