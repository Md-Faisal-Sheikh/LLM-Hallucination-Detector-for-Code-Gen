"""Top-level orchestration: source code in, AnalysisResult out."""
from __future__ import annotations

from collections import Counter
from typing import Optional

from .detectors import detect_import_members, detect_packages, detect_symbols
from .extractor import extract
from .knowledge import Oracle
from .schema import AnalysisResult, Category, Finding, Severity


def _score(findings) -> float:
    """Saturating risk score in [0, 1]. Only verified hallucinations contribute,
    and each distinct (category, symbol) counts once.
    raw = (#distinct HIGH) + 0.4*(#distinct MEDIUM);  score = 1 - 0.5**raw."""
    high, med = set(), set()
    for f in findings:
        if f.category == Category.UNVERIFIED:
            continue
        key = (f.category.value, f.symbol)
        if f.severity == Severity.HIGH:
            high.add(key)
        elif f.severity == Severity.MEDIUM:
            med.add(key)
    raw = len(high) + 0.4 * len(med)
    return round(1.0 - 0.5 ** raw, 4)


def _dedup(findings):
    """Keep one finding per (category, symbol, line); preserve order by position."""
    seen = set()
    out = []
    for f in sorted(findings, key=lambda f: (f.line, f.col)):
        key = (f.category.value, f.symbol, f.line)
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


class Engine:
    def __init__(self, allow_network: bool = True) -> None:
        self.oracle = Oracle(allow_network=allow_network)

    def analyze(self, source: str, language: str = "python") -> AnalysisResult:
        if language != "python":
            return AnalysisResult(language=language, parsed_ok=False, findings=[Finding(
                category=Category.UNVERIFIED, severity=Severity.INFO,
                message=f"Language '{language}' is not supported by this prototype (Python only).",
                symbol=language)])

        ext, err = extract(source)
        if err is not None:
            f = Finding(
                category=Category.SYNTAX_ERROR, severity=Severity.HIGH,
                message=f"Code does not parse: {err.msg}.",
                symbol="<syntax>",
                line=err.lineno or 0, col=(err.offset or 1) - 1,
                evidence="ast.parse raised SyntaxError",
            )
            return AnalysisResult(language=language, parsed_ok=False, findings=[f],
                                  hallucination_score=_score([f]),
                                  summary={"syntax_error": 1})

        findings = []
        findings.extend(detect_packages(ext, self.oracle))
        findings.extend(detect_import_members(ext, self.oracle))
        findings.extend(detect_symbols(ext, self.oracle))
        findings = _dedup(findings)

        counts = Counter(f.category.value for f in findings)
        summary = dict(counts)
        summary["usages_examined"] = len(ext.usages)
        summary["imports"] = len([v for v in ext.imports.values() if v])
        summary["hallucinations"] = sum(
            1 for f in findings if f.category != Category.UNVERIFIED)

        return AnalysisResult(
            language=language,
            findings=findings,
            hallucination_score=_score(findings),
            summary=summary,
            parsed_ok=True,
        )


_default_engine: Optional[Engine] = None


def analyze_code(source: str, language: str = "python", allow_network: bool = True) -> AnalysisResult:
    """Convenience wrapper using a process-wide engine (caches PyPI + imports)."""
    global _default_engine
    if _default_engine is None or _default_engine.oracle.allow_network != allow_network:
        _default_engine = Engine(allow_network=allow_network)
    return _default_engine.analyze(source, language=language)
