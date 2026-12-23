"""contamcheck: n-gram contamination check of an eval set against corpora, prompts and RAG docs."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from .check import Thresholds, load_eval, load_scores, run, score_split
from .ngrams import Index


def to_markdown(results, idx, split, args) -> str:
    c = Counter(r.status for r in results)
    total = len(results)
    lines = ["# Eval contamination report", "",
             f"- Eval items: {total}; corpus: {idx.docs} documents, {idx.tokens:,} tokens; n-gram sizes {', '.join(map(str, idx.ns))}",
             "- " + ", ".join(f"{k}: {c[k]} ({c[k] / total:.0%})" for k in ("contaminated", "partial", "clean", "too-short") if c[k]),
             ""]
    if split:
        lines += ["## Score split", "", "| Subset | Items | Mean score |", "|---|---:|---:|"]
        for k, n in (("all", total), ("clean", split["n_clean"]), ("contaminated", split["n_contaminated"])):
            v = split[k]
            lines.append(f"| {k} | {n if k != 'all' else sum(1 for r in results if r.id in args.scores_ids)} | "
                         f"{'n/a' if v is None else f'{v:.3f}'} |")
        if split["gap"] is not None:
            lo, hi = split["gap_ci95"]
            lines += ["", f"Contaminated items score **{split['gap']:+.3f}** vs clean items "
                          f"(95% bootstrap CI {lo:+.3f} to {hi:+.3f}). Report the clean-subset score."]
        lines.append("")
    flagged = [r for r in results if r.status in ("contaminated", "partial")]
    if flagged:
        lines += ["## Flagged items", "", "| Item | Status | Question overlap | Answer overlap | Longest verbatim span | Found in |",
                  "|---|---|---:|---:|---:|---|"]
        for r in sorted(flagged, key=lambda r: (r.status != "contaminated", -r.question_overlap)):
            ao = "-" if r.answer_overlap is None else f"{r.answer_overlap:.0%}"
            lines.append(f"| {r.id} | {r.status} | {r.question_overlap:.0%} | {ao} | {r.longest_span} tokens | "
                         f"{'; '.join(r.sources[:2])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="contamcheck", description=__doc__)
    ap.add_argument("eval", help="eval set JSONL")
    ap.add_argument("corpus", nargs="+", help="files or folders: training data, few-shot prompts, RAG documents")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--question-field", default="question")
    ap.add_argument("--answer-field", default="answer")
    ap.add_argument("--n", type=int, default=13, help="main n-gram size (a second size of 8 covers short items)")
    ap.add_argument("--keep-template-ngrams", action="store_true",
                    help="count n-grams shared by 10%%+ of eval items (template text) as evidence too")
    ap.add_argument("--scores", help="CSV id,score with per-item results, to measure score inflation")
    ap.add_argument("--max-contaminated", type=float, help="fail (exit 1) if the contaminated share is above this, e.g. 0.01")
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    try:
        items = load_eval(a.eval, a.id_field, a.question_field, a.answer_field)
        idx = Index.build(a.corpus, ns=(a.n, min(8, a.n)))
        scores = load_scores(a.scores) if a.scores else {}
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    results = run(items, idx, Thresholds(), ignore_template=not a.keep_template_ngrams)
    split = score_split(results, scores) if scores else None
    a.scores_ids = set(scores)
    md = to_markdown(results, idx, split, a)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(md)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(json.dumps(
            {"items": [r.to_dict() for r in results], "score_split": split}, indent=2) + "\n")
    if not a.md and not a.json:
        print(md)
    share = sum(r.status == "contaminated" for r in results) / max(1, len(results))
    if a.max_contaminated is not None and share > a.max_contaminated:
        print(f"contaminated share {share:.1%} > {a.max_contaminated:.1%}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
