"""Writes a synthetic eval set, a corpus with planted leaks and per-item scores. All text is made up."""
import json
import random
from pathlib import Path

here = Path(__file__).parent
rng = random.Random(11)
NAMES = ["Asha", "Ravi", "Meera", "Kabir", "Ishaan", "Tara", "Neel", "Zoya", "Arjun", "Diya"]
ITEMS = ["notebooks", "mangoes", "train tickets", "paint tubes", "seed packets", "bus passes"]

items = []
for k in range(40):
    name, other, thing = rng.choice(NAMES), rng.choice(NAMES), rng.choice(ITEMS)
    a, b, c = rng.randint(12, 90), rng.randint(3, 11), rng.randint(2, 9)
    q = (f"{name} buys {a} {thing} at the Saturday market and gives {b} of them to {other}. "
         f"Then {name} splits the rest equally into {c} boxes and keeps the leftovers. "
         f"How many {thing} are left over after filling the boxes?")
    ans = (f"{name} has {a} - {b} = {a - b} {thing} after giving some to {other}. "
           f"{a - b} divided by {c} leaves a remainder of {(a - b) % c}, so the answer is {(a - b) % c}.")
    items.append({"id": f"q{k:02d}", "question": q, "answer": ans})
(here / "eval.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")

corpus = here / "corpus"
corpus.mkdir(exist_ok=True)
# 1. a scraped "practice problems" page that copied six eval items word for word
blog = ["# Weekend maths practice", "", "Here are some problems our readers sent in. Try them before reading the solutions.", ""]
for x in items[:6]:
    blog += [f"Problem: {x['question']}", "", f"Solution: {x['answer']}", ""]
(corpus / "scraped_practice_page.md").write_text("\n".join(blog))
# 2. two eval items reused as few-shot examples in a prompt file
shots = [{"role": "user", "content": items[6]["question"]}, {"role": "assistant", "content": items[6]["answer"]},
         {"role": "user", "content": items[7]["question"]}, {"role": "assistant", "content": items[7]["answer"]}]
(corpus / "fewshot_prompt.json").write_text(json.dumps({"messages": shots}, indent=2))
# 3. paraphrases of four items: same numbers, different wording (should NOT count as contamination)
para = []
for x in items[8:12]:
    words = x["question"].split()
    para.append(f"At a weekly bazaar someone purchased {words[2]} {words[3]} items, handed a few to a friend, "
                f"and packed the remainder into equal crates. What remains unpacked?")
(corpus / "paraphrased_forum.txt").write_text("\n\n".join(para))
# 4. unrelated material
(corpus / "handbook.txt").write_text("Leave requests go through the portal. " * 50)

scores = ["id,score"]
for i, x in enumerate(items):
    leaked = i < 8
    scores.append(f"{x['id']},{1 if leaked or rng.random() < 0.55 else 0}")
(here / "scores.csv").write_text("\n".join(scores) + "\n")
print("eval.jsonl, corpus/, scores.csv written")
