from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

_TOK = re.compile(r"[^\W_]+")
TEXT_EXT = {".txt", ".md", ".rst", ".html", ".csv", ".py", ".json", ".jsonl", ".yaml", ".yml"}


def tokens(text: str) -> list[str]:
    return _TOK.findall(unicodedata.normalize("NFKC", text).lower())


def h(gram: tuple[str, ...]) -> int:
    return int.from_bytes(hashlib.blake2b(" ".join(gram).encode(), digest_size=8).digest(), "big")


def grams(toks: list[str], n: int) -> list[int]:
    return [h(tuple(toks[i:i + n])) for i in range(len(toks) - n + 1)]


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def iter_documents(paths: list[str]):
    """Yield (source, text). JSON/JSONL are flattened to their string values."""
    for p in paths:
        pp = Path(p)
        files = sorted(f for f in pp.rglob("*") if f.is_file() and f.suffix.lower() in TEXT_EXT) \
            if pp.is_dir() else [pp]
        for f in files:
            raw = f.read_text(encoding="utf-8", errors="replace")
            if f.suffix.lower() == ".jsonl":
                for n, line in enumerate(raw.splitlines(), start=1):
                    try:
                        yield f"{f}:{n}", "\n".join(_strings(json.loads(line)))
                    except json.JSONDecodeError:
                        yield f"{f}:{n}", line
            elif f.suffix.lower() == ".json":
                try:
                    yield str(f), "\n".join(_strings(json.loads(raw)))
                except json.JSONDecodeError:
                    yield str(f), raw
            else:
                yield str(f), raw


class Index:
    """n-gram hashes of a corpus at one or more n, remembering the first source of each."""

    def __init__(self, ns=(13, 8)):
        self.ns = tuple(sorted(set(ns), reverse=True))
        self.first: dict[int, dict[int, str]] = {n: {} for n in self.ns}
        self.docs = 0
        self.tokens = 0

    @property
    def n(self) -> int:
        return self.ns[0]

    def add(self, source: str, text: str) -> None:
        toks = tokens(text)
        self.docs += 1
        self.tokens += len(toks)
        for n in self.ns:
            table = self.first[n]
            for g in grams(toks, n):
                table.setdefault(g, source)

    def n_for(self, length: int) -> int | None:
        """Largest n that fits an item of this many tokens."""
        return next((n for n in self.ns if n <= length), None)

    @classmethod
    def build(cls, paths: list[str], ns=(13, 8), exclude: set[str] | None = None) -> "Index":
        idx = cls(ns)
        for src, text in iter_documents(paths):
            if exclude and any(src.startswith(e) for e in exclude):
                continue
            idx.add(src, text)
        return idx
