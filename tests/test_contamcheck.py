import json
import subprocess
import sys
from pathlib import Path

import pytest

from contamcheck.check import Thresholds, check_item, load_eval, run, score_split, template_ngrams, ItemResult
from contamcheck.cli import main
from contamcheck.ngrams import Index, grams, iter_documents, tokens

EX = Path(__file__).parent.parent / "examples"
Q = ("A delivery van leaves the depot at 7 am carrying 48 parcels and drops 6 parcels at every stop "
     "along the ring road. After how many stops is the van empty?")
A = "The van drops 6 parcels per stop, 48 divided by 6 is 8, so it is empty after 8 stops in total."


def idx_of(*texts, ns=(13, 8)):
    idx = Index(ns)
    for i, t in enumerate(texts):
        idx.add(f"doc{i}", t)
    return idx


def test_tokens_and_grams():
    assert tokens("Héllo, WORLD! It's 7am.") == ["héllo", "world", "it", "s", "7am"]
    assert len(grams(tokens("a b c d e"), 3)) == 3
    assert grams(tokens("a b"), 3) == []


def test_verbatim_copy_inside_other_text_is_contaminated():
    idx = idx_of("Blog post. Here is a fun one: " + Q + " Solution: " + A + " Thanks for reading.")
    r = check_item("x", Q, A, idx, Thresholds())
    assert r.status == "contaminated" and r.question_overlap == 1.0 and r.answer_overlap == 1.0
    assert r.sources == ["doc0"] and r.longest_span >= 25


def test_paraphrase_is_not_contaminated():
    para = ("A courier truck starts from the warehouse with 48 boxes and leaves 6 at each halt on the "
            "circular road; when does it run out?")
    r = check_item("x", Q, A, idx_of(para), Thresholds())
    assert r.status == "clean"


def test_partial_and_answer_only_leaks():
    half = " ".join(tokens(Q)[:20])
    r = check_item("x", Q, None, idx_of(half), Thresholds())
    assert r.status == "partial" and 0.2 <= r.question_overlap < 0.5
    ans_only = check_item("x", Q, A, idx_of(A), Thresholds())
    assert ans_only.status == "partial" and ans_only.answer_overlap == 1.0


def test_short_items_use_the_smaller_n_and_tiny_ones_are_reported():
    short_q = "What is the capital city of the state of Kerala in India?"  # 12 tokens < 13
    r = check_item("s", short_q, None, idx_of("quiz: " + short_q), Thresholds())
    assert r.status == "contaminated"
    assert check_item("t", "Capital of Kerala?", None, idx_of("x"), Thresholds()).status == "too-short"


def test_template_ngrams_are_ignored():
    tpl = ("Read the question below carefully. Answer with a single whole number and show your "
           "working in exactly one short line, without any units or extra explanation please. ")
    items = [{"id": str(k), "q": tpl + f"What is {k} plus {k + 3}?", "a": None}
             for k in range(10)]
    idx = idx_of(tpl * 3)  # the corpus only contains the shared instruction text
    assert all(r.status == "clean" for r in run(items, idx))
    assert any(r.status != "clean" for r in run(items, idx, ignore_template=False))
    assert template_ngrams(items, (8,))[8]


def test_documents_from_json_jsonl_and_folders(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps({"messages": [{"content": Q}]}) + "\nnot json\n")
    (tmp_path / "b.json").write_text(json.dumps({"shots": [A]}))
    (tmp_path / "skip.bin").write_bytes(b"\x00\x01")
    docs = list(iter_documents([str(tmp_path)]))
    assert [Path(s.split(":")[0]).name for s, _ in docs] == ["a.jsonl", "a.jsonl", "b.json"]
    idx = Index.build([str(tmp_path)])
    assert check_item("x", Q, A, idx, Thresholds()).status == "contaminated"


def test_score_split_and_bootstrap():
    res = [ItemResult(f"c{i}", "clean", 0, None, 0) for i in range(20)] + \
          [ItemResult(f"d{i}", "contaminated", 1, None, 40) for i in range(10)]
    scores = {f"c{i}": (1.0 if i % 2 else 0.0) for i in range(20)} | {f"d{i}": 1.0 for i in range(10)}
    s = score_split(res, scores)
    assert s["clean"] == 0.5 and s["contaminated"] == 1.0 and s["gap"] == 0.5
    lo, hi = s["gap_ci95"]
    assert 0 < lo <= 0.5 <= hi
    assert score_split(res[:20], scores)["gap"] is None


def test_load_eval_validation(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text(json.dumps({"id": 1, "prompt": "x"}) + "\n")
    with pytest.raises(ValueError):
        load_eval(p)
    assert load_eval(p, q_field="prompt")[0] == {"id": "1", "q": "x", "a": None}


def test_example_and_cli(tmp_path):
    subprocess.run([sys.executable, str(EX / "make_examples.py")], check=True, capture_output=True)
    out = tmp_path / "r.json"
    args = [str(EX / "eval.jsonl"), str(EX / "corpus"), "--scores", str(EX / "scores.csv"), "--json", str(out)]
    assert main(args + ["--max-contaminated", "0.05"]) == 1
    data = json.loads(out.read_text())
    bad = sorted(i["id"] for i in data["items"] if i["status"] == "contaminated")
    assert bad == [f"q0{k}" for k in range(8)]  # 6 scraped + 2 few-shot; paraphrases (q08-q11) are not
    assert data["score_split"]["gap"] > 0.3
    assert main(args + ["--max-contaminated", "0.5"]) == 0
    assert main([str(tmp_path / "missing.jsonl"), str(EX / "corpus")]) == 2
