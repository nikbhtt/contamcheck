"""Per-item overlap, classification and the clean-vs-contaminated score split."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .ngrams import Index, grams, tokens


@dataclass
class Thresholds:
    question_overlap: float = 0.5   # share of the question's n-grams found
    partial_overlap: float = 0.2
    span_tokens: int = 50           # a verbatim run this long is contamination on its own
    min_answer_tokens: int = 8      # shorter answers ("Paris") are not evidence


@dataclass
class ItemResult:
    id: str
    status: str  # clean | partial | contaminated | too-short
    question_overlap: float
    answer_overlap: float | None
    longest_span: int
    sources: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def _overlap(toks: list[str], idx: Index, common: dict[int, set[int]] | None = None):
    n = idx.n_for(len(toks))
    if n is None:
        return None, 0, []
    table = idx.first[n]
    skip = (common or {}).get(n, set())
    gs = [g for g in grams(toks, n) if g not in skip]
    if not gs:
        return 0.0, 0, []
    hits = [g in table for g in gs]
    run = best = 0
    for hit in hits:
        run = run + 1 if hit else 0
        best = max(best, run)
    srcs = []
    for g, hit in zip(gs, hits):
        if hit and table[g] not in srcs:
            srcs.append(table[g])
    span = best + n - 1 if best else 0
    return sum(hits) / len(hits), span, srcs[:5]


def check_item(item_id: str, question: str, answer: str | None, idx: Index, th: Thresholds,
               common: dict[int, set[int]] | None = None) -> ItemResult:
    q = tokens(question)
    qo, qspan, qsrc = _overlap(q, idx, common)
    ao, aspan, asrc = (None, 0, [])
    a = tokens(answer or "")
    if len(a) >= th.min_answer_tokens:
        ao, aspan, asrc = _overlap(a, idx, common)
    span = max(qspan, aspan)
    srcs = list(dict.fromkeys(qsrc + asrc))
    if qo is None:
        status = "too-short"
    elif qo >= th.question_overlap or span >= th.span_tokens or (ao is not None and ao >= 0.9 and qo > 0):
        status = "contaminated"
    elif qo >= th.partial_overlap or (ao or 0) >= th.partial_overlap:
        status = "partial"
    else:
        status = "clean"
    return ItemResult(item_id, status, round(qo or 0.0, 3), None if ao is None else round(ao, 3), span, srcs)


def load_eval(path: str | Path, id_field="id", q_field="question", a_field="answer") -> list[dict]:
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if q_field not in obj:
            raise ValueError(f"{path}:{n}: missing field {q_field!r}")
        items.append({"id": str(obj.get(id_field, n)), "q": str(obj[q_field]),
                      "a": None if obj.get(a_field) is None else str(obj[a_field])})
    return items


def load_scores(path: str | Path) -> dict[str, float]:
    out = {}
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        if line.strip():
            k, v = line.split(",", 1)
            out[k.strip()] = float(v)
    return out


def score_split(results: list[ItemResult], scores: dict[str, float], seed: int = 0, boot: int = 2000) -> dict:
    clean = [scores[r.id] for r in results if r.status == "clean" and r.id in scores]
    dirty = [scores[r.id] for r in results if r.status == "contaminated" and r.id in scores]
    allv = [scores[r.id] for r in results if r.id in scores]
    mean = (lambda xs: sum(xs) / len(xs) if xs else None)
    out = {"all": mean(allv), "clean": mean(clean), "contaminated": mean(dirty),
           "n_clean": len(clean), "n_contaminated": len(dirty), "gap": None, "gap_ci95": None}
    if clean and dirty:
        out["gap"] = out["contaminated"] - out["clean"]
        rng = random.Random(seed)
        diffs = sorted(mean([rng.choice(dirty) for _ in dirty]) - mean([rng.choice(clean) for _ in clean])
                       for _ in range(boot))
        out["gap_ci95"] = [diffs[int(0.025 * boot)], diffs[int(0.975 * boot) - 1]]
    return out


def template_ngrams(eval_items: list[dict], ns, share: float = 0.1, min_items: int = 3) -> dict[int, set[int]]:
    """n-grams that appear in many eval items are shared template text, not evidence of a leak."""
    out: dict[int, set[int]] = {}
    limit = max(min_items, int(share * len(eval_items)))
    for n in ns:
        df: dict[int, int] = {}
        for it in eval_items:
            for g in set(grams(tokens(it["q"] + " " + (it["a"] or "")), n)):
                df[g] = df.get(g, 0) + 1
        out[n] = {g for g, c in df.items() if c >= limit}
    return out


def run(eval_items: list[dict], idx: Index, th: Thresholds | None = None,
        ignore_template: bool = True) -> list[ItemResult]:
    th = th or Thresholds()
    common = template_ngrams(eval_items, idx.ns) if ignore_template else None
    return [check_item(i["id"], i["q"], i["a"], idx, th, common) for i in eval_items]
