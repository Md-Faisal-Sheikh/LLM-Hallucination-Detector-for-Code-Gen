"""Command-line interface for HalluDetect.

Usage:
    python -m halludetect path/to/file.py
    python -m halludetect path/to/file.py --json
    cat snippet.py | python -m halludetect -
    python -m halludetect file.py --no-network    # skip PyPI lookups

Exit code is 0 when no verified hallucinations are found, 1 otherwise, so the
CLI can be dropped straight into a pre-commit hook or CI gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import analyze_code
from .schema import Category, Severity

# ---- terminal colours (auto-disabled when not a tty) -----------------------
_COLOR = sys.stdout.isatty()


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _COLOR else s


_SEV_COLOR = {
    Severity.HIGH: "91",     # red
    Severity.MEDIUM: "93",   # yellow
    Severity.LOW: "94",      # blue
    Severity.INFO: "90",     # grey
}
_CAT_LABEL = {
    Category.HALLUCINATED_PACKAGE: "hallucinated package",
    Category.HALLUCINATED_SYMBOL: "hallucinated symbol",
    Category.INVALID_SIGNATURE: "invalid signature",
    Category.SYNTAX_ERROR: "syntax error",
    Category.UNVERIFIED: "unverified",
}


def _read_source(target: str) -> str:
    if target == "-":
        return sys.stdin.read()
    p = Path(target)
    if not p.exists():
        sys.stderr.write(f"halludetect: no such file: {target}\n")
        raise SystemExit(2)
    return p.read_text(encoding="utf-8")


def _render_human(result, target: str) -> None:
    name = "<stdin>" if target == "-" else target
    halls = result.hallucinations
    unverified = [f for f in result.findings if f.category == Category.UNVERIFIED]

    bar = _c("1", f"HalluDetect  {name}")
    print(bar)
    score_pct = f"{result.hallucination_score * 100:.1f}%"
    tag = _c("91", score_pct) if result.hallucination_score >= 0.5 else _c("92", score_pct)
    print(f"  risk score : {tag}")
    print(f"  parsed     : {'yes' if result.parsed_ok else 'NO (syntax error)'}")
    print(f"  findings   : {len(halls)} hallucination(s), {len(unverified)} unverified")
    print()

    if not result.findings:
        print(_c("92", "  clean — no issues found."))
        return

    for f in sorted(result.findings, key=lambda x: (x.line, x.col)):
        if f.category == Category.UNVERIFIED:
            continue
        sev = _c(_SEV_COLOR.get(f.severity, "0"), f.severity.value.upper())
        loc = _c("90", f"L{f.line}:{f.col}")
        cat = _CAT_LABEL.get(f.category, f.category.value)
        print(f"  {loc}  {sev:<16} [{cat}] {f.symbol}")
        print(f"        {f.message}")
        if f.evidence:
            print(_c("90", f"        evidence: {f.evidence}"))
        if f.suggestions:
            print(_c("96", f"        did you mean: {', '.join(f.suggestions)}?"))
        print(_c("90", f"        taxonomy: {f.taxonomy}"))
        print()

    if unverified:
        print(_c("90", "  unverified (oracle unavailable, not counted):"))
        for f in unverified:
            print(_c("90", f"    L{f.line}: {f.symbol} — {f.message}"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="halludetect",
        description="Execution-free static detector for hallucinated packages, "
                    "symbols and call signatures in LLM-generated Python.",
    )
    ap.add_argument("target", help="Python file to analyse, or '-' for stdin")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    ap.add_argument("--no-network", action="store_true",
                    help="do not query PyPI (unknown packages become 'unverified')")
    ap.add_argument("--language", default="python")
    args = ap.parse_args(argv)

    source = _read_source(args.target)
    result = analyze_code(source, language=args.language,
                          allow_network=not args.no_network)

    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
    else:
        _render_human(result, args.target)

    return 1 if result.hallucinations else 0


if __name__ == "__main__":
    raise SystemExit(main())
