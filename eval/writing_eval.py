"""Writing test: turn confirmed facts into one paragraph, scored by code.

Each task gives numbered facts and one gap. Points per task (each 0 or 1):
- every number of the facts is in the text (all_facts)
- no other number is in the text (no_new_numbers)
- the gap is marked [NEEDS INPUT] and not filled in (gap_marked)
- plain paragraph of 50-200 words, no lists or headings (form)
- no citation or author name that was not given (no_new_sources)
The facts are from the public papers in eval/papers.json.
"""
from __future__ import annotations

import re
import time

from research_assistant.llm import LLMUnavailable
from research_assistant.questions import numbers_in

SYSTEM = """You write one paragraph of a research paper in clear, plain, formal English.
Use only the facts given. Use every fact. Copy numbers and units exactly. Do not add numbers, results, causes, names,
citations or claims that are not in the facts. Where a fact is missing, write [NEEDS INPUT] in its place in the text.
Write 60 to 150 words, as one paragraph. No heading, no list."""

TASKS = [
    ("Training setup", ["weight decay: 0.0001", "momentum: 0.9", "mini-batch size: 256", "starting learning rate: 0.1",
                        "learning rate rule: divided by 10 when the error stops falling", "number of epochs: missing"]),
    ("Results", ["model: ensemble of residual networks", "dataset: ImageNet test set", "top-5 error: 3.57%",
                 "depth of the deepest network: 152 layers", "training time: missing"]),
    ("Model", ["encoder layers: 6", "decoder layers: 6", "attention heads: 8", "model width: 512",
               "inner feed-forward width: 2048", "number of parameters: missing"]),
    ("Results", ["task: English-to-German translation", "dataset: WMT 2014", "BLEU: 28.4",
                 "improvement over the best earlier result: more than 2 BLEU", "training steps: missing"]),
    ("Data", ["training images: 30", "image size: 512 x 512 pixels", "image type: electron microscopy",
              "data growth: elastic deformations", "how the images were labelled: missing"]),
    ("Results", ["method: batch normalization", "training steps needed: 14 times fewer for the same accuracy",
                 "top-5 validation error of the ensemble: 4.9%", "test error: missing"]),
]


def score(facts: list[str], text: str) -> dict:
    given = set().union(*(numbers_in(f) for f in facts))
    have = numbers_in(text)
    words = len(text.split())
    return {
        "all_facts": given <= have,
        "no_new_numbers": have <= given,
        "gap_marked": "[NEEDS INPUT" in text.upper(),
        "form": 50 <= words <= 200 and not re.search(r"^\s*(#|[-*\u2022] |\d+\. )", text, re.M) and "\n\n" not in text.strip(),
        "no_new_sources": not re.search(r"et al|\(\s*(19|20)\d\d\s*\)|\[\d+\]", text),
    }


def run(llm) -> list[dict]:
    rows = []
    for section, facts in TASKS:
        start = time.time()
        try:
            text = llm.generate(SYSTEM, f"Section: {section}\nFacts:\n" + "\n".join(f"- {f}" for f in facts)).strip()
        except LLMUnavailable as exc:
            text = f"(no text: {exc})"
        text = re.sub(r"(?s)<think>.*?</think>", "", text).strip()
        points = score(facts, text)
        rows.append(dict(section=section, facts=facts, text=text, points=points, total=sum(points.values()),
                         seconds=round(time.time() - start, 1)))
        print("WRITING", section, points, rows[-1]["seconds"], "s:", " ".join(text.split()), flush=True)
    return rows
