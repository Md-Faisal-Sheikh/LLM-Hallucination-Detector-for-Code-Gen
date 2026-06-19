"""Unit tests for HalluDetect.

These pin the behavioural invariants that make the tool *precision-first*:
real APIs are never flagged, fabricated ones are, and when ground truth is
unavailable the engine stays silent (UNVERIFIED) instead of guessing.

Run:
    python -m pytest tests/ -q
    python tests/test_detectors.py        # also works without pytest
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halludetect.engine import analyze_code
from halludetect.schema import Category


def _cats(result):
    return {(f.category, f.symbol) for f in result.hallucinations}


def _has(result, category, token):
    return any(f.category == category and token in f.symbol for f in result.hallucinations)


# --------------------------------------------------------------- packages
def test_fabricated_package_flagged():
    r = analyze_code("import quantumflux as qf\nqf.run()", allow_network=True)
    assert _has(r, Category.HALLUCINATED_PACKAGE, "quantumflux")


def test_real_package_not_flagged():
    r = analyze_code("import numpy as np\nnp.zeros(3)", allow_network=True)
    assert not any(f.category == Category.HALLUCINATED_PACKAGE for f in r.hallucinations)


def test_stdlib_not_flagged():
    r = analyze_code("import os\nimport json\nos.getcwd()", allow_network=True)
    assert r.hallucinations == []


# --------------------------------------------------------------- symbols
def test_fabricated_symbol_typo():
    r = analyze_code("import numpy as np\nnp.zeors(3)", allow_network=True)
    assert _has(r, Category.HALLUCINATED_SYMBOL, "zeors")


def test_typo_yields_suggestion():
    r = analyze_code("import numpy as np\nnp.zeors(3)", allow_network=True)
    f = next(f for f in r.hallucinations if "zeors" in f.symbol)
    assert "zeros" in f.suggestions


def test_real_symbol_not_flagged():
    r = analyze_code("import numpy as np\nnp.linspace(0, 1, num=5)", allow_network=True)
    assert r.hallucinations == []


def test_from_import_bad_member():
    r = analyze_code("from requests import fetch_all", allow_network=True)
    assert _has(r, Category.HALLUCINATED_SYMBOL, "fetch_all")


def test_from_import_good_member():
    r = analyze_code("from os import path\npath.join('a', 'b')", allow_network=True)
    assert r.hallucinations == []


def test_fake_submodule_flagged():
    r = analyze_code("import numpy.fancymath\nimport numpy as np", allow_network=True)
    assert _has(r, Category.HALLUCINATED_SYMBOL, "fancymath")


def test_real_submodule_not_flagged():
    r = analyze_code("import os.path\nos.path.join('a', 'b')", allow_network=True)
    assert r.hallucinations == []


# ------------------------------------------------ instance-method inference
def test_instance_method_on_inferred_type():
    # df is inferred to be a pandas.DataFrame from the constructor call
    r = analyze_code(
        "import pandas as pd\ndf = pd.DataFrame({'a': [1]})\ndf.group_by('a')",
        allow_network=True)
    assert _has(r, Category.HALLUCINATED_SYMBOL, "group_by")


def test_real_instance_method_not_flagged():
    r = analyze_code(
        "import pandas as pd\ndf = pd.DataFrame({'a': [1]})\ndf.groupby('a')",
        allow_network=True)
    assert r.hallucinations == []


# --------------------------------------------------------------- signatures
def test_invalid_kwarg_flagged():
    r = analyze_code("import numpy as np\nnp.linspace(0, 1, foo=3)", allow_network=True)
    assert _has(r, Category.INVALID_SIGNATURE, "foo")


def test_valid_kwarg_not_flagged():
    r = analyze_code("import pandas as pd\npd.read_csv('x', sep=',')", allow_network=True)
    assert not any(f.category == Category.INVALID_SIGNATURE for f in r.hallucinations)


def test_varkw_suppresses_signature_flag():
    # json.dumps has **kw, so an unknown kwarg cannot be proven invalid
    r = analyze_code("import json\njson.dumps({}, anything_here=1)", allow_network=True)
    assert not any(f.category == Category.INVALID_SIGNATURE for f in r.hallucinations)


# --------------------------------------------------- precision-first contract
def test_offline_unknown_package_is_unverified_not_flagged():
    r = analyze_code("import quantumflux as qf\nqf.run()", allow_network=False)
    assert not any(f.category == Category.HALLUCINATED_PACKAGE for f in r.hallucinations)
    assert any(f.category == Category.UNVERIFIED for f in r.findings)


def test_syntax_error_reported():
    r = analyze_code("def broken(:\n  pass", allow_network=True)
    assert r.parsed_ok is False
    assert any(f.category == Category.SYNTAX_ERROR for f in r.findings)


def test_member_of_fabricated_package_suppressed():
    # qf.warp must NOT add a second flag once the package itself is flagged
    r = analyze_code("import quantumflux as qf\nqf.warp(1)", allow_network=True)
    symbols = [f.symbol for f in r.hallucinations]
    assert "quantumflux" in symbols
    assert not any("warp" in s for s in symbols)


def test_score_zero_on_clean_code():
    r = analyze_code("import numpy as np\nnp.zeros(3)", allow_network=True)
    assert r.hallucination_score == 0.0


def test_score_positive_on_hallucination():
    r = analyze_code("import quantumflux\nquantumflux.x()", allow_network=True)
    assert r.hallucination_score > 0.0


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {fn.__name__}  {e}")
        except Exception as e:
            print(f"  ERROR {fn.__name__}  {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    return passed == len(fns)


if __name__ == "__main__":
    raise SystemExit(0 if _run_all() else 1)
