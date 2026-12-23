# Eval contamination report

- Eval items: 40; corpus: 4 documents, 955 tokens; n-gram sizes 13, 8
- contaminated: 8 (20%), partial: 6 (15%), clean: 26 (65%)

## Score split

| Subset | Items | Mean score |
|---|---:|---:|
| all | 40 | 0.550 |
| clean | 26 | 0.462 |
| contaminated | 8 | 1.000 |

Contaminated items score **+0.538** vs clean items (95% bootstrap CI +0.346 to +0.731). Report the clean-subset score.

## Flagged items

| Item | Status | Question overlap | Answer overlap | Longest verbatim span | Found in |
|---|---|---:|---:|---:|---|
| q00 | contaminated | 100% | 100% | 35 tokens | corpus/scraped_practice_page.md |
| q01 | contaminated | 100% | 100% | 35 tokens | corpus/scraped_practice_page.md |
| q02 | contaminated | 100% | 100% | 34 tokens | corpus/scraped_practice_page.md |
| q03 | contaminated | 100% | 100% | 35 tokens | corpus/scraped_practice_page.md |
| q04 | contaminated | 100% | 100% | 29 tokens | corpus/scraped_practice_page.md |
| q05 | contaminated | 100% | 100% | 35 tokens | corpus/scraped_practice_page.md |
| q06 | contaminated | 100% | 100% | 35 tokens | corpus/fewshot_prompt.json |
| q07 | contaminated | 100% | 100% | 35 tokens | corpus/fewshot_prompt.json |
| q08 | partial | 23% | 8% | 17 tokens | corpus/scraped_practice_page.md |
| q11 | partial | 22% | 0% | 17 tokens | corpus/scraped_practice_page.md |
| q12 | partial | 22% | 8% | 17 tokens | corpus/fewshot_prompt.json |
| q18 | partial | 22% | 8% | 17 tokens | corpus/scraped_practice_page.md |
| q15 | partial | 0% | 54% | 19 tokens | corpus/scraped_practice_page.md |
| q17 | partial | 0% | 50% | 18 tokens | corpus/fewshot_prompt.json |
