# HalluDetect

**Execution-free static detection of hallucinated packages, symbols, and call
signatures in LLM-generated Python.**

LLMs routinely invent things that look real: a package that was never published,
a method that doesn't exist on a class, a keyword argument the function never
accepted. HalluDetect catches all three **without running the code** and
**without access to the model that produced it** — it grounds every name in the
snippet against sources of truth (PyPI + the public API surface of the real
installed libraries) and only flags a name when it has positive evidence the
name does not exist.

```
L3:0  HIGH    [hallucinated package]  quantumflux
        No distribution named 'quantumflux' exists on PyPI (slopsquatting risk).
        evidence: PyPI returned 404 for candidate(s): quantumflux

L4:0  HIGH    [hallucinated symbol]   requests.fetch_all
        Cannot import 'fetch_all' from 'requests' (no such member).
        evidence: introspection of requests has no attribute 'fetch_all'

L7:0  HIGH    [hallucinated symbol]   DataFrame.group_by
        'group_by' is not a member of DataFrame (inferred type of 'df').
        evidence: did you mean: groupby?
```

---

## Where this sits in the literature (and the wedge)

Code-generation hallucination is a **crowded, fast-moving area** — this project
does not try to found it. It targets a specific gap.

- **Taxonomy / survey.** Lee et al., *Hallucination by Code Generation LLMs:
  Taxonomy, Benchmarks, Mitigation, and Challenges* (arXiv:2504.20799),
  catalogs the buckets. HalluDetect's three categories map directly onto its
  *Knowledge/Semantic* sub-classes — dependency/package fabrication, invalid
  reference (undefined program element), and API knowledge conflict (signature
  misuse) — plus the *Syntactic* bucket for unparseable code. Every finding is
  tagged with its taxonomy bucket so results line up with the survey.
- **Package hallucination, measured.** Spracklen et al., *We Have a Package for
  You!* (USENIX Security 2025; arXiv:2406.10279) quantifies package
  hallucination (≈5–22% of generated installs) and introduces *slopsquatting*
  as the supply-chain threat. Follow-up work (arXiv:2605.17062) shows frontier
  models still fabricate at 4–6%. This line of work is largely **measurement and
  registry-side**.
- **Mitigation.** De-Hallucinator (Eghbali & Pradel, 2024) reduces hallucination
  via **retrieval augmentation at generation time**.

**The gap HalluDetect fills.** Existing reference/API detectors typically
**execute** the code (import it in a sandbox, run a test) to discover what
breaks — costly, unsafe on untrusted LLM output, and impossible when the
dependencies aren't installed. Decoding-time monitors need **logit/decoding
access** to the generating model. And the three buckets above are usually
handled by **separate** tools. HalluDetect is a single **execution-free,
model-agnostic** static verifier that grounds **package + symbol + signature**
hallucinations at **per-symbol granularity**, on *any* Python regardless of how
it was produced, **precision-first**.

That is a narrow, defensible wedge — not a claim to own the field.

### The one honest nuance: "execution-free"

HalluDetect **never imports or runs the snippet under analysis.** It *does*
import **trusted, already-installed third-party libraries** to read their public
API surface (e.g. it imports `pandas` to ask whether `DataFrame.group_by`
exists). That is the scoped trust boundary: untrusted code is parsed with the
`ast` module and never executed; ground-truth libraries are introspected. If a
library is *not* installed and *not* resolvable, the relevant usage is reported
as **unverified** — never flagged.

---

## Precision-first contract

The engine flags a name **only** when it has positive evidence of
non-existence (a PyPI 404, a failed attribute lookup on a real object). When the
oracle can't be reached — offline, or an uninstalled third-party package — the
usage is emitted in a separate, non-alarming **`unverified`** channel and is
**never** counted as a hallucination. Absence of evidence is not evidence of
hallucination.

This is visible in the evaluation below: with networking **off**, package
existence can't be checked, so package recall drops to zero — but **precision
stays at 1.000 and there are zero false positives.** The tool goes quiet rather
than guessing.

---

## Results on the bundled benchmark

`eval/dataset.jsonl` is a balanced, hand-labeled set of 26 snippets (8 clean,
7 package, 8 symbol, 4 signature labels), built around `numpy` / `pandas` /
`requests` / the stdlib so ground truth is resolvable in-environment.

```
category            P       R      F1    TP  FP  FN
------------------------------------------------------
package          1.000   1.000   1.000   7   0   0
symbol           1.000   1.000   1.000   8   0   0
signature        1.000   1.000   1.000   4   0   0
------------------------------------------------------
OVERALL          1.000   1.000   1.000  19   0   0
clean snippets: 8/8 fully clear, 0 false positives
```

**Read this honestly:** the benchmark and the detector were authored together,
so 1.0/1.0 demonstrates internal consistency and the absence of obvious
false-positive traps — *not* generalization. A publishable evaluation needs a
**held-out, independently sourced** corpus (e.g. sampling real completions from
several models and hand-labeling, or extending the Spracklen package corpus with
a reference/signature split). That is the natural next step, not a finished
claim.

Reproduce:

```bash
python eval/evaluate.py                # network on  -> table above
python eval/evaluate.py --no-network   # offline     -> precision-first degradation
python eval/evaluate.py --json         # machine-readable
```

---

## Architecture

```
                         ┌──────────────────────────────┐
   snippet (untrusted) ──►  extractor.py  (ast only)     │  never executes snippet
                         │    imports / usages / calls    │
                         └──────────────┬─────────────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │  detectors.py (pure rules)     │
                         │   packages · symbols · sigs    │
                         └──────────────┬─────────────────┘
                                        ▼
                         ┌──────────────────────────────┐
   ground truth ────────►  knowledge.py  (Oracle)        │  PyPI + library
   (PyPI, stdlib,        │   verify / resolve / signature │  introspection
    installed libs)      └──────────────┬─────────────────┘
                                        ▼
                            engine.py  ── AnalysisResult (findings + score)
                                        │
              ┌─────────────────────────┼─────────────────────────┐
              ▼                         ▼                         ▼
           cli.py                  backend/app.py            ide/vscode-extension
       (terminal / CI)            (FastAPI /analyze)         (inline diagnostics)
                                        ▲
                                  dashboard/index.html
                                  (paste-and-check UI)
```

- **`halludetect/extractor.py`** — pure `ast` walk. Pulls imports, attribute
  chains, and call shapes (positional count, `*args`/`**kwargs`, keyword names).
  Never imports or evaluates the snippet.
- **`halludetect/knowledge.py`** — the `Oracle`: stdlib membership,
  PyPI existence (cached), import-name→distribution aliasing
  (`cv2`→`opencv-python`, …), longest-importable-prefix resolution of dotted
  names, signature extraction, and `difflib` near-miss suggestions.
- **`halludetect/detectors.py`** — precision-first rules; emit `unverified`
  whenever ground truth is unavailable. Includes lightweight type inference for
  instance methods (constructor returns and known return types).
- **`halludetect/engine.py`** — orchestration, de-duplication, and the aggregate
  risk score.

---

## Run it

### Package + CLI

```bash
pip install -e .            # or: pip install pydantic requests
python -m halludetect path/to/file.py
python -m halludetect file.py --json          # machine-readable
python -m halludetect file.py --no-network    # skip PyPI
cat snippet.py | python -m halludetect -      # stdin
```

Exit code is `1` when verified hallucinations are found, `0` otherwise — drop it
straight into a pre-commit hook or CI gate.

### Backend

```bash
pip install -r backend/requirements.txt
uvicorn backend.app:app --reload --port 8000
# POST /analyze {code, language?, allow_network?} -> AnalysisResult
# GET  /health   GET /taxonomy
```

### Dashboard

Open `dashboard/index.html` in a browser. Point the **analyzer** field at the
backend (default `http://localhost:8000`), paste code, **Run check**. Each flag
shows the evidence behind it and its taxonomy bucket. Built-in example snippets
let you try it immediately. (No data is stored anywhere; state lives only in the
page.)

### VS Code extension

```bash
cd ide/vscode-extension      # then press F5 in VS Code to launch an Extension Host
```

Checks the active Python file on save (configurable: on save / while typing /
manual) and renders findings as inline diagnostics. Configure the backend URL
and PyPI toggle in settings. *Structurally complete; it must be launched inside
VS Code, which this build environment can't do, so it ships untested-in-situ.*

### Tests

```bash
python tests/test_detectors.py     # or: python -m pytest tests/ -q
```

---

## What's robust vs. best-effort

**Robust** (positive ground truth, low false-positive risk):
- package existence — stdlib, installed distributions, PyPI presence;
- module-level symbol existence reached through the import path
  (`np.zeors`, `pd.read_jsonl`);
- `from pkg import member` and dotted submodule imports (`import numpy.fancymath`);
- instance-method existence when the receiver's type is inferable from its
  constructor (`df = pd.DataFrame(...); df.group_by(...)`);
- unknown-keyword and too-many-positional checks on import-path, module-level
  callables that expose an introspectable Python signature.

**Best-effort / known limits:**
- general instance-method type inference — only constructor returns and
  known-return-type assignments are tracked; arbitrary dataflow isn't, so some
  instance-method hallucinations are missed (reported conservatively, not
  falsely);
- C-level functions whose signatures `inspect` can't read — signature checks are
  skipped (no coverage, but no false positives);
- functions with `**kwargs` — unknown keywords can't be proven invalid, so they
  are deliberately *not* flagged;
- star-imports and names created dynamically at runtime
  (`getattr`/`__getattr__`, plugin registries);
- non-Python languages — emitted as `unverified` (the verifier is Python-only).

The design consistently trades recall for precision: a missed hallucination is
cheaper than crying wolf on real code.

---

## Layout

```
halludetect/        core library (extractor, knowledge/oracle, detectors, engine, cli)
backend/            FastAPI service over the engine
dashboard/          single-page paste-and-check UI
ide/vscode-extension/   inline-diagnostics editor plugin
eval/               labeled benchmark + evaluation harness
tests/              unit tests pinning the precision-first invariants
```

## License

MIT.
