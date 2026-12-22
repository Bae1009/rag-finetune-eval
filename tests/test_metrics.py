import json
from pathlib import Path

from rft.format import REFUSAL, target_answer
from rft.leakage import find_leaks
from rft.metrics import grade, summarize

S = Path(__file__).resolve().parents[1] / "data" / "sample"
load = lambda n: [json.loads(l) for l in (S / n).read_text(encoding="utf-8").splitlines() if l.strip()]


def by_id(rows):
    return {r["id"]: r for r in rows}


def test_target_answer_formats():
    ev = by_id(load("eval.jsonl"))
    assert target_answer(ev["e1"]).endswith("[doc:fin-03]")
    assert target_answer(ev["e3"]) == REFUSAL


def test_grading_catches_each_failure_type():
    ev = by_id(load("eval.jsonl"))
    out = {r["id"]: r["output"] for r in load("base_outputs.jsonl")}
    g = {i: grade(ev[i], out[i]) for i in ev}
    assert g["e1"].correct                                   # right value, right citation
    assert g["e2"].unsupported_num and not g["e2"].correct   # 28 appears in no document
    assert not g["e3"].refusal_ok                            # should have refused, made something up
    assert g["e4"].should_refuse is False and not g["e4"].refusal_ok  # false refusal


def test_citation_outside_context_is_wrong():
    ev = by_id(load("eval.jsonl"))["e1"]
    assert not grade(ev, "1박 12만 원입니다. [doc:fin-03] [doc:it-02]").citation_ok


def test_summary():
    ev = load("eval.jsonl")
    out = {r["id"]: r["output"] for r in load("base_outputs.jsonl")}
    s = summarize([grade(e, out[e["id"]]) for e in ev])
    assert s["n"] == 4 and s["correct"] == 1
    assert s["refusal_accuracy_on_unanswerable"] == 0.0
    assert s["false_refusal_rate"] == round(1 / 3, 3)


def test_leakage_blocks_near_duplicates():
    train = [{"id": "t1", "question": "연차는 처음에 며칠 받나요?"}]
    assert find_leaks(train, [{"id": "e1", "question": "연차는 처음에 며칠 받나요"}])
    assert not find_leaks(train, [{"id": "e2", "question": "VPN 비밀번호 변경 주기는?"}])
    assert not find_leaks(load("train.jsonl"), load("eval.jsonl"))
