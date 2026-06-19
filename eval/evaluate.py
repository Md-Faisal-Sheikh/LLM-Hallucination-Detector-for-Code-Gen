"""Evaluate HalluDetect against eval/dataset.jsonl.

Matching protocol
-----------------
A gold label is (type, token). It maps to an engine category and is considered
*detected* if some finding of the matching category has the token as a
substring of its `symbol`. Matching is greedy and one-to-one per snippet:
each finding can satisfy at most one label.

Counting
--------
  TP  = gold label satisfied by >=1 finding
  FN  = gold label with no matching finding
  FP  = hallucination-category finding that satisfies no gold label
UNVERIFIED findings are ignored entirely (treated as non-detections), which is
exactly the precision-first contract: absence of ground truth is never a flag.

Run:
    python eval/evaluate.py
    python eval/evaluate.py --no-network    # offline (packages -> unverified)
    python eval/evaluate.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halludetect.engine import analyze_code
from halludetect.schema import Category

TYPE_TO_CAT = {
    "package": Category.HALLUCINATED_PACKAGE.value,
    "symbol": Category.HALLUCINATED_SYMBOL.value,
    "signature": Category.INVALID_SIGNATURE.value,
}
CATS = [Category.HALLUCINATED_PACKAGE.value,
        Category.HALLUCINATED_SYMBOL.value,
        Category.INVALID_SIGNATURE.value]


def _matches(label, finding) -> bool:
    return (TYPE_TO_CAT.get(label["type"]) == finding["category"]
            and label["symbol"] in finding["symbol"])


def evaluate(path: Path, allow_network: bool) -> dict:
    items = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

    # per-category and overall confusion counts
    tp = {c: 0 for c in CATS}
    fp = {c: 0 for c in CATS}
    fn = {c: 0 for c in CATS}
    per_item = []

    for it in items:
        result = analyze_code(it["code"], language=it["language"],
                              allow_network=allow_network)
        findings = [f for f in result.model_dump(mode="json")["findings"]
                    if f["category"] != Category.UNVERIFIED.value]

        used = [False] * len(findings)
        item_tp, item_fn = 0, 0

        # try to satisfy each gold label with an unused finding
        for label in it["labels"]:
            cat = TYPE_TO_CAT[label["type"]]
            hit = -1
            for i, f in enumerate(findings):
                if not used[i] and _matches(label, f):
                    hit = i
                    break
            if hit >= 0:
                used[hit] = True
                tp[cat] += 1
                item_tp += 1
            else:
                fn[cat] += 1
                item_fn += 1

        # A leftover finding is a false positive only if it corresponds to NO
        # gold label at all. A second finding that corefers to an already-
        # satisfied label (e.g. the same fabricated symbol flagged at both its
        # import site and its call site) is a duplicate true detection, not a
        # false alarm, so it must not be penalised as precision loss.
        item_fp = 0
        for i, f in enumerate(findings):
            if used[i] or f["category"] not in fp:
                continue
            corefers = any(_matches(label, f) for label in it["labels"])
            if not corefers:
                fp[f["category"]] += 1
                item_fp += 1

        spurious = [f["symbol"] for i, f in enumerate(findings)
                    if not used[i] and f["category"] in fp
                    and not any(_matches(label, f) for label in it["labels"])]
        per_item.append({
            "id": it["id"], "tp": item_tp, "fp": item_fp, "fn": item_fn,
            "n_labels": len(it["labels"]),
            "leftover": spurious,
        })

    def prf(t, fpos, fneg):
        p = t / (t + fpos) if (t + fpos) else 1.0
        r = t / (t + fneg) if (t + fneg) else 1.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return p, r, f1

    cats_report = {}
    for c in CATS:
        p, r, f1 = prf(tp[c], fp[c], fn[c])
        cats_report[c] = {"tp": tp[c], "fp": fp[c], "fn": fn[c],
                          "precision": p, "recall": r, "f1": f1}

    TP, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    p, r, f1 = prf(TP, FP, FN)
    overall = {"tp": TP, "fp": FP, "fn": FN, "precision": p, "recall": r, "f1": f1}

    # clean-snippet false-positive rate (snippets with zero gold labels)
    clean = [pi for pi in per_item if pi["n_labels"] == 0]
    clean_fp = sum(pi["fp"] for pi in clean)
    clean_clear = sum(1 for pi in clean if pi["fp"] == 0)

    return {"overall": overall, "by_category": cats_report,
            "per_item": per_item, "n_items": len(items),
            "clean": {"n": len(clean), "fully_clear": clean_clear, "false_positives": clean_fp}}


def _print(rep: dict, allow_network: bool) -> None:
    line = "=" * 66
    print(line)
    print(f"HalluDetect evaluation   ({rep['n_items']} snippets, "
          f"network={'on' if allow_network else 'off'})")
    print(line)
    hdr = f"{'category':<24}{'P':>8}{'R':>8}{'F1':>8}{'TP':>5}{'FP':>5}{'FN':>5}"
    print(hdr)
    print("-" * 66)
    labels = {
        "hallucinated_package": "package",
        "hallucinated_symbol": "symbol",
        "invalid_signature": "signature",
    }
    for cat, m in rep["by_category"].items():
        print(f"{labels.get(cat, cat):<24}"
              f"{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}"
              f"{m['tp']:>5}{m['fp']:>5}{m['fn']:>5}")
    print("-" * 66)
    o = rep["overall"]
    print(f"{'OVERALL':<24}{o['precision']:>8.3f}{o['recall']:>8.3f}{o['f1']:>8.3f}"
          f"{o['tp']:>5}{o['fp']:>5}{o['fn']:>5}")
    print(line)
    c = rep["clean"]
    print(f"clean snippets: {c['fully_clear']}/{c['n']} fully clear, "
          f"{c['false_positives']} false positive(s)")

    # surface any misses / spurious flags for transparency
    misses = [pi for pi in rep["per_item"] if pi["fn"] or pi["fp"]]
    if misses:
        print("-" * 66)
        print("items with FN/FP:")
        for pi in misses:
            extra = f"  leftover={pi['leftover']}" if pi["leftover"] else ""
            print(f"  {pi['id']:<26} tp={pi['tp']} fp={pi['fp']} fn={pi['fn']}{extra}")
    print(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-network", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--dataset", default=str(Path(__file__).parent / "dataset.jsonl"))
    args = ap.parse_args(argv)

    rep = evaluate(Path(args.dataset), allow_network=not args.no_network)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        _print(rep, allow_network=not args.no_network)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
