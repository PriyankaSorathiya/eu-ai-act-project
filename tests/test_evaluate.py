"""Tests for Step 6 evaluation code (metrics, judge parsing, test set quality)."""
import json

import pytest

import src.evaluate as ev
from src.eval_ragas import build_samples


def art(law, number, kind="article"):
    return {"law": law, "type": kind, "number": number}


def test_retrieval_scores():
    results = [[art("GDPR", "17"), art("GDPR", "5")],      # right at rank 1
               [art("GDPR", "1"), art("AI Act", "5")],     # right at rank 2
               [art("GDPR", "2")]]                          # missed
    expected = [[art("GDPR", "17")], [art("AI Act", "5")], [art("GDPR", "99")]]
    s = ev.retrieval_scores(results, expected)
    assert s["hit@1"] == pytest.approx(1 / 3)
    assert s["hit@3"] == pytest.approx(2 / 3)
    assert s["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert s["ranks"] == [1, 2, None]


def test_parse_judge_handles_messy_output():
    assert ev.parse_judge('Sure! {"correct": 4, "grounded": true, "reason": "ok"} Hope this helps')["correct"] == 4
    bad = ev.parse_judge("I think it's good")
    assert bad["correct"] is None and bad["grounded"] is None
    assert ev.parse_judge('{"correct": 9, "grounded": "yes"}') == {"correct": None, "grounded": None, "reason": ""}


def test_score_answer():
    q = {"expected": [art("GDPR", "17")]}
    cited = {"sources": [{"law": "GDPR", "type": "article", "article": "17", "cited": True}], "status": "answered"}
    wrong = {"sources": [{"law": "GDPR", "type": "article", "article": "5", "cited": True}], "status": "answered"}
    assert ev.score_answer(q, cited) == {"cites_right": True}
    assert ev.score_answer(q, wrong) == {"cites_right": False}
    assert ev.score_answer({"expected": []}, {"status": "off_topic"}) == {"off_topic_ok": True}
    assert ev.score_answer({"expected": []}, {"status": "answered"}) == {"off_topic_ok": False}


def test_report_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ev, "EVAL_DIR", tmp_path)
    (tmp_path / "retrieval.json").write_text(json.dumps({"vector": {
        "hit@1": 0.5, "hit@3": 0.7, "hit@6": 0.8, "mrr": 0.6, "seconds_per_question": 0.2}}))
    rows = [{"id": "q1", "status": "answered", "seconds": 3, "cites_right": True, "correct": 4, "grounded": True},
            {"id": "q2", "status": "off_topic", "seconds": 1, "off_topic_ok": True}]
    (tmp_path / "answers_vector.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ev.write_report()
    text = (tmp_path / "results.md").read_text()
    assert "| Step 4: vector search | 50% | 70% | 80% | 0.60 | 0.2 |" in text
    assert "| Step 4: vector search | 2 | 4.0 | 100% | 100% | 1/1 |" in text


def test_ragas_samples_only_use_real_answers():
    questions = {"q1": {"question": "Q?", "expected": [art("GDPR", "17")], "reference": "R"},
                 "q2": {"question": "Pizza?", "expected": [], "reference": "off_topic"}}
    rows = [{"id": "q1", "status": "answered", "answer": "A [1]", "sources": [{"text": "chunk"}]},
            {"id": "q2", "status": "off_topic", "answer": "no", "sources": []}]
    assert build_samples(rows, questions) == [
        {"user_input": "Q?", "retrieved_contexts": ["chunk"], "response": "A [1]", "reference": "R"}]


def test_question_set_is_well_formed():
    questions = ev.load_questions()
    assert len(questions) >= 50
    assert len({q["id"] for q in questions}) == len(questions)
    assert {q["lang"] for q in questions} == {"en", "de"}
    assert sum(1 for q in questions if not q["expected"]) >= 4  # off-topic questions
    for q in questions:
        assert q["question"] and q["reference"]
        for e in q["expected"]:
            assert e["law"] in ("AI Act", "GDPR") and e["type"] in ("article", "recital", "annex")
