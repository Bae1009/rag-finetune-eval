"""Grading rules. All deterministic, no LLM judge.

Per example we compute:
  correct        : the whole answer is acceptable (see `grade`)
  refusal_ok     : refused when it should, did not refuse when it should not
  citation_ok    : cites at least one gold document and no document outside the context
  key_value_ok   : every required key value (numbers, names) appears in the answer
  unsupported_num: the answer contains a number that does not appear in the context
                   (the most common hallucination in document QA)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .format import citations, is_refusal

NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in NUM_RE.findall(text)}


@dataclass
class Grade:
    id: str
    should_refuse: bool
    refusal_ok: bool
    citation_ok: bool
    key_value_ok: bool
    unsupported_num: bool
    correct: bool


def grade(example: dict, output: str) -> Grade:
    should_refuse = not example.get("gold_doc_ids")
    refused = is_refusal(output)
    refusal_ok = refused == should_refuse

    context_ids = {d["id"] for d in example["docs"]}
    cited = citations(output)
    if should_refuse:
        citation_ok = not cited
    else:
        citation_ok = bool(cited & set(example["gold_doc_ids"])) and cited <= context_ids

    keys = example.get("key_values", [])
    key_value_ok = should_refuse or all(k in output for k in keys)

    context_nums = set().union(*(_numbers(d["text"]) for d in example["docs"])) | _numbers(example["question"])
    answer_text = re.sub(r"\[doc:[^\]]+\]", "", output)
    unsupported_num = bool(_numbers(answer_text) - context_nums)

    correct = refusal_ok and citation_ok and key_value_ok and not unsupported_num
    return Grade(example["id"], should_refuse, refusal_ok, citation_ok, key_value_ok, unsupported_num, correct)


def summarize(grades: list[Grade]) -> dict:
    n = len(grades)
    ans = [g for g in grades if not g.should_refuse]
    ref = [g for g in grades if g.should_refuse]
    rate = lambda xs, f: round(sum(f(g) for g in xs) / len(xs), 3) if xs else None
    return {
        "n": n,
        "correct": sum(g.correct for g in grades),
        "accuracy": rate(grades, lambda g: g.correct),
        "refusal_accuracy_on_unanswerable": rate(ref, lambda g: g.refusal_ok),
        "false_refusal_rate": rate(ans, lambda g: not g.refusal_ok),
        "citation_accuracy": rate(ans, lambda g: g.citation_ok),
        "key_value_accuracy": rate(ans, lambda g: g.key_value_ok),
        "unsupported_number_rate": rate(grades, lambda g: g.unsupported_num),
    }


def to_rows(grades: list[Grade]) -> list[dict]:
    return [asdict(g) for g in grades]
