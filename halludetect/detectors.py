"""Detection rules. Pure functions over (Extraction, Oracle) -> [Finding].

Precision-first contract enforced here:
  * A hallucination Finding (HIGH/MEDIUM) is emitted ONLY with positive evidence
    of non-existence from a definitive oracle source.
  * Anything we cannot resolve becomes an UNVERIFIED note (never counted as a
    hallucination, never inflates the score).
"""
from __future__ import annotations

import inspect
from typing import Dict, List, Optional

from .extractor import CallInfo, Extraction, Usage
from .knowledge import Oracle, Resolution
from .schema import Category, Finding, Severity


def _compose(base_dotted: str, attrs: List[str]) -> str:
    return base_dotted + ("." + ".".join(attrs) if attrs else "")


def detect_packages(ext: Extraction, oracle: Oracle) -> List[Finding]:
    findings: List[Finding] = []
    for top, line, col in ext.package_tops:
        verdict = oracle.verify_package(top)
        if verdict.exists is False:
            findings.append(Finding(
                category=Category.HALLUCINATED_PACKAGE,
                severity=Severity.HIGH,
                message=f"No distribution named '{top}' exists on PyPI (likely hallucinated / slopsquatting risk).",
                symbol=top,
                line=line, col=col, end_line=line, end_col=col + len(top),
                evidence=f"PyPI returned 404 for candidate(s): {', '.join(verdict.dist_candidates)}",
            ))
        elif verdict.exists is None:
            findings.append(Finding(
                category=Category.UNVERIFIED,
                severity=Severity.INFO,
                message=f"Could not verify package '{top}' (no network or indeterminate PyPI response).",
                symbol=top, line=line, col=col,
                evidence="package existence undetermined",
            ))
    return findings


def _alias_base(ext: Extraction, root: str) -> Optional[str]:
    """Return the import base-dotted for `root`, applying the shadowing rule:
    a name that is ever an assignment target is treated as a variable, not an
    import alias (resolved via inferred type instead)."""
    if root in ext.assigned_names:
        return None
    base = ext.imports.get(root)
    return base  # may be None for relative imports


def _infer_var_types(ext: Extraction, oracle: Oracle) -> Dict[str, List[str]]:
    """Best-effort `var -> [candidate class dotted]` from `var = callee(...)`."""
    var_types: Dict[str, List[str]] = {}
    for target, rhs in ext.assignments:
        if rhs.root in ext.assigned_names:        # rhs is itself a variable
            continue
        base = ext.imports.get(rhs.root)
        if not base:
            continue
        callee_dotted = _compose(base, rhs.attrs)
        res = oracle.resolve_dotted(callee_dotted)
        if res.status != "ok" or not callable(res.obj):
            continue
        types = oracle.return_types(res.obj)
        if types:
            var_types[target] = types
    return var_types


def detect_import_members(ext: Extraction, oracle: Oracle) -> List[Finding]:
    """Verify that `from pkg import member` / `import pkg.sub` bindings exist."""
    findings: List[Finding] = []
    for rec in ext.import_records:
        # For `import a.b.c` (no asname) base_dotted is just the top `a`, but the
        # submodule a.b.c is still loaded and must be checked. full_module carries it.
        dotted = rec.full_module or rec.base_dotted
        if not dotted or "." not in dotted:
            continue  # plain top-level import (or relative) -> handled elsewhere
        top = dotted.split(".")[0]
        verdict = oracle.verify_package(top)
        if verdict.exists is False:
            continue  # package detector covers it
        res = oracle.resolve_dotted(dotted)
        if res.status == "missing_attr":
            sugg = oracle.near_matches(res.missing_attr, res.parent)
            findings.append(Finding(
                category=Category.HALLUCINATED_SYMBOL,
                severity=Severity.HIGH,
                message=f"Cannot import '{res.missing_attr}' from '{res.parent_dotted}' (no such member).",
                symbol=f"{res.parent_dotted}.{res.missing_attr}",
                line=rec.line, col=rec.col, end_line=rec.line, end_col=rec.col,
                suggestions=sugg,
                evidence=f"introspection of {res.parent_dotted} has no attribute '{res.missing_attr}'"
                         + (f"; did you mean: {', '.join(sugg)}?" if sugg else ""),
            ))
    return findings


def _signature_findings(usage: Usage, obj, oracle: Oracle, dotted: str) -> List[Finding]:
    """Check call args against a module-level function / constructor signature.
    Skipped for instance methods (handled by existence checks only)."""
    ci: CallInfo = usage.call  # type: ignore[assignment]
    if ci is None:
        return []
    sig = oracle.signature_of(obj)
    if sig is None:
        return []
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
    valid_kw = {n for n, p in params.items()
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
    pos_capacity = sum(1 for p in params.values()
                       if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))
    out: List[Finding] = []

    # unknown keyword argument
    if not has_var_kw:
        for kw in ci.kwargs:
            if kw not in valid_kw:
                sugg = [n for n in __import__("difflib").get_close_matches(kw, sorted(valid_kw), n=3, cutoff=0.6)]
                out.append(Finding(
                    category=Category.INVALID_SIGNATURE,
                    severity=Severity.MEDIUM,
                    message=f"'{dotted}' has no keyword argument '{kw}'.",
                    symbol=f"{dotted}(...{kw}=...)",
                    line=usage.line, col=usage.col, end_line=usage.end_line, end_col=usage.end_col,
                    suggestions=sugg,
                    evidence=f"valid keywords: {', '.join(sorted(valid_kw)) or '(none)'}",
                ))

    # too many positional arguments
    if not has_var_pos and not ci.has_star_args and ci.n_pos > pos_capacity:
        out.append(Finding(
            category=Category.INVALID_SIGNATURE,
            severity=Severity.MEDIUM,
            message=f"'{dotted}' takes at most {pos_capacity} positional argument(s) but {ci.n_pos} given.",
            symbol=f"{dotted}(+{ci.n_pos} pos)",
            line=usage.line, col=usage.col, end_line=usage.end_line, end_col=usage.end_col,
            evidence=f"positional capacity = {pos_capacity}",
        ))
    return out


def detect_symbols(ext: Extraction, oracle: Oracle) -> List[Finding]:
    findings: List[Finding] = []
    var_types = _infer_var_types(ext, oracle)
    halluc_tops = {top for top, _, _ in ext.package_tops
                   if oracle.verify_package(top).exists is False}

    for usage in ext.usages:
        root = usage.root
        via_import = _alias_base(ext, root)

        if via_import is not None:
            _classify_import_usage(usage, via_import, oracle, halluc_tops, findings)
        elif root in var_types:
            _classify_instance_usage(usage, var_types[root], oracle, findings)
        # else: local variable / builtin / unknown root -> not a candidate
    return findings


def _classify_import_usage(usage: Usage, base: str, oracle: Oracle,
                           halluc_tops, findings: List[Finding]) -> None:
    top = base.split(".")[0]
    if top in halluc_tops:
        return
    dotted = _compose(base, usage.attrs)
    res: Resolution = oracle.resolve_dotted(dotted)

    if res.status == "ok":
        if usage.call is not None and callable(res.obj):
            findings.extend(_signature_findings(usage, res.obj, oracle, dotted))
        return
    if res.status == "missing_attr":
        sugg = oracle.near_matches(res.missing_attr, res.parent)
        findings.append(Finding(
            category=Category.HALLUCINATED_SYMBOL, severity=Severity.HIGH,
            message=f"'{res.missing_attr}' is not a member of '{res.parent_dotted}'.",
            symbol=f"{res.parent_dotted}.{res.missing_attr}",
            line=usage.line, col=usage.col, end_line=usage.end_line, end_col=usage.attr_end_col,
            suggestions=sugg,
            evidence=f"introspection of {res.parent_dotted} has no attribute '{res.missing_attr}'"
                     + (f"; did you mean: {', '.join(sugg)}?" if sugg else ""),
        ))
        return
    # no_base / error
    verdict = oracle.verify_package(top)
    if verdict.exists is False:
        return
    findings.append(Finding(
        category=Category.UNVERIFIED, severity=Severity.INFO,
        message=f"Could not verify symbol '{dotted}' "
                f"({'package not installed' if verdict.exists else 'oracle unavailable'}).",
        symbol=dotted, line=usage.line, col=usage.col,
        evidence="introspection unavailable in this environment",
    ))


def _classify_instance_usage(usage: Usage, candidate_types: List[str],
                             oracle: Oracle, findings: List[Finding]) -> None:
    """`var.attr...` where var has inferred candidate class type(s). Flag only
    if the attribute chain is missing on EVERY candidate type (sound under the
    union of possible runtime types)."""
    if not usage.attrs:
        return
    missing_on_all = True
    a_parent = None
    a_missing = ""
    for t in candidate_types:
        res = oracle.resolve_dotted(_compose(t, usage.attrs))
        if res.status == "ok":
            return  # exists on at least one possible type -> not a hallucination
        if res.status == "missing_attr":
            a_parent, a_missing = res.parent, res.missing_attr
        else:
            return  # could not introspect a candidate -> bail (precision-first)
    if missing_on_all and a_missing:
        type_disp = candidate_types[0].split(".")[-1] if len(candidate_types) == 1 \
            else "/".join(t.split(".")[-1] for t in candidate_types)
        sugg = oracle.near_matches(a_missing, a_parent)
        findings.append(Finding(
            category=Category.HALLUCINATED_SYMBOL, severity=Severity.HIGH,
            message=f"'{a_missing}' is not a member of {type_disp} "
                    f"(inferred type of '{usage.root}').",
            symbol=f"{type_disp}.{a_missing}",
            line=usage.line, col=usage.col, end_line=usage.end_line, end_col=usage.attr_end_col,
            suggestions=sugg,
            evidence=f"'{a_missing}' absent on inferred type(s): {', '.join(candidate_types)}"
                     + (f"; did you mean: {', '.join(sugg)}?" if sugg else ""),
        ))
