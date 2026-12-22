"""Answer format the model is trained to follow.

Every answer must either
  (a) answer from the given documents and cite them as [doc:<id>], or
  (b) refuse with the fixed sentence REFUSAL when no document supports an answer.

A fixed format makes grading mechanical: we can check citations and refusals
with regex instead of asking another LLM to judge.
"""
from __future__ import annotations

import re
from typing import Iterable

REFUSAL = "제공된 문서에서 근거를 찾을 수 없습니다."
CITE_RE = re.compile(r"\[doc:([A-Za-z0-9_\-]+)\]")

SYSTEM = (
    "너는 사내 문서 검색 도우미다. 아래 문서만 근거로 답하고, 사용한 문서를 [doc:ID]로 표시한다. "
    f"문서에 근거가 없으면 정확히 '{REFUSAL}'라고만 답한다."
)


def render_context(docs: Iterable[dict]) -> str:
    return "\n\n".join(f"[doc:{d['id']}]\n{d['text']}" for d in docs)


def build_messages(question: str, docs: list[dict], answer: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"문서:\n{render_context(docs)}\n\n질문: {question}"},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def target_answer(example: dict) -> str:
    """Training target: answer + citations, or the refusal sentence."""
    if not example.get("gold_doc_ids"):
        return REFUSAL
    cites = " ".join(f"[doc:{i}]" for i in example["gold_doc_ids"])
    return f"{example['answer']} {cites}"


def citations(text: str) -> set[str]:
    return set(CITE_RE.findall(text))


def is_refusal(text: str) -> bool:
    return REFUSAL in text.strip()
