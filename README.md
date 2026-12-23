# contamcheck

[![CI](https://github.com/nikbhtt/contamcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/contamcheck/actions/workflows/ci.yml)

**Is your eval score real, or did the test questions leak?** contamcheck checks every item of an eval set against your training data, few-shot prompt files and RAG documents. It uses the n-gram overlap method from published contamination analyses. Given per-item scores, it also tells you **how much the leak inflates your number**.

## What it does

- **N-gram index of the corpus.** It indexes 13-grams by default, plus 8-grams so short questions are covered too, and remembers where each n-gram was first seen.
  - Folders are walked.
  - JSON and JSONL files are flattened to their string values, so chat logs, few-shot `messages` and fine-tuning files all work.
- **Per item:** the share of the question's n-grams found in the corpus, the same for the answer (if it has 8 or more tokens), the longest verbatim run, and the source files.
- **Status:**
  - `contaminated`: at least 50% of the question's n-grams were found, or a verbatim run of 50 or more tokens, or the whole answer was found next to any question overlap;
  - `partial`: at least 20% overlap on the question or the answer;
  - `clean`;
  - `too-short`: under 8 tokens, so there's no evidence either way.
- **Template text is ignored.** N-grams shared by 10% or more of the eval items, like "show your working…" boilerplate, aren't counted as evidence. Otherwise every templated benchmark looks contaminated. `--keep-template-ngrams` turns this off.
- **Score split.** With `--scores id,score` it reports the mean score on the clean and contaminated subsets, the gap between them and a 95% bootstrap CI. Report the clean-subset number.
- **CI gate.** `--max-contaminated 0.01` fails the build when more than 1% of items have leaked.

The only dependency is Python. The index keeps 64-bit hashes in memory, so it suits corpora up to a few hundred million tokens on a normal machine. For more than that, shard the corpus.

## Use

```bash
pip install -e .
contamcheck eval.jsonl train_data/ prompts/fewshot.json rag_docs/ \
    --scores model_results.csv --md contamination.md --json contamination.json --max-contaminated 0.01
```

The eval file is JSONL. Field names are configurable with `--id-field`, `--question-field` and `--answer-field`. The scores file is a CSV with the header `id,score`.

## Example

`python examples/make_examples.py` writes a **synthetic** 40-item maths eval and a corpus built to test the method:

- a scraped "practice problems" page that copies **6** items word for word, mixed with other text;
- a few-shot prompt file that reuses **2** items;
- a forum file with **4 paraphrases** (same numbers, different wording). These should not count as contamination;
- unrelated handbook text.

[examples/report.md](examples/report.md) shows the result:
- exactly the 8 copied items are flagged as contaminated, each with its source file;
- the paraphrases aren't flagged;
- a few items get a `partial` warning because they share names and objects with leaked items;
- on the planted scores, the contaminated items score **+0.54** above the clean ones (95% CI +0.35 to +0.73).

## Limits

- N-gram overlap finds copies and light edits, not paraphrases or translations. A clean result is a lower bound on contamination, not proof of none.
- It can only check the data you give it. Model pre-training data you can't see stays unchecked.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

The tests cover:
- tokenising, including Unicode;
- a verbatim copy hidden in other text, a paraphrase, and partial and answer-only leaks;
- short items and the smaller n;
- template n-gram filtering;
- the JSON, JSONL and folder loaders;
- the bootstrap score split;
- eval validation;
- the example end to end.

MIT licensed.
