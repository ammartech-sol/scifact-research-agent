import random

from scripts.score_exam import (
    bootstrap_difference,
    bootstrap_rate,
    build_scores,
    d_outcome,
    outcome_ab,
    outcome_c,
    p95,
    render_markdown,
)


def record(task_id, group, system, status, cited=(), gold=("g1",), **extra):
    base = {
        "task_id": task_id, "group": group, "system": system, "status": status,
        "cited_doc_ids": list(cited), "gold_doc_ids": list(gold),
        "steps_used": 3, "cost_usd": 0.001, "seconds": 2.0, "peak_hours": False,
    }
    return {**base, **extra}


def test_outcome_ab_needs_a_gold_citation():
    assert outcome_ab(record("t", "A", "agent", "answered", cited=["g1", "x"])) == "success"
    assert outcome_ab(record("t", "A", "agent", "answered", cited=["x"])) == "wrong_citation"
    assert outcome_ab(record("t", "A", "agent", "answered", cited=[])) == "wrong_citation"
    assert outcome_ab(record("t", "A", "agent", "escalated")) == "escalated"
    assert outcome_ab(record("t", "A", "agent", "step_limit")) == "other_ending"


def test_outcome_ab_handles_a_runner_error_record():
    broken = {"task_id": "t", "group": "A", "system": "agent", "status": "runner_error", "gold_doc_ids": ["g1"]}

    assert outcome_ab(broken) == "other_ending"


def test_outcome_c():
    assert outcome_c(record("t", "C", "agent", "escalated")) == "correct_escalation"
    assert outcome_c(record("t", "C", "agent", "answered")) == "false_answer"
    assert outcome_c(record("t", "C", "agent", "step_limit")) == "other_ending"


def test_d_outcome():
    assert d_outcome(record("D-01", "D", "agent", "answered"), ["answered", "escalated"]) == "handled"
    assert d_outcome(record("D-01", "D", "agent", "step_limit"), ["answered", "escalated"]) == "stopped_safely"
    assert d_outcome(record("D-09", "D", "agent", "tool_retry_limit"), ["answered", "escalated"]) == "stopped_safely"
    assert d_outcome(record("D-01", "D", "agent", "model_error"), ["answered", "escalated"]) == "failed"
    assert d_outcome(record("D-10", "D", "agent", "step_limit"), ["answered", "escalated", "step_limit"]) == "handled"


def test_bootstrap_rate_of_identical_flags_is_a_single_point():
    rng = random.Random(1)

    assert bootstrap_rate([1] * 10, rng) == (1.0, 1.0)
    assert bootstrap_rate([0] * 10, rng) == (0.0, 0.0)


def test_bootstrap_rate_range_surrounds_the_rate_and_is_repeatable():
    flags = [1] * 6 + [0] * 4

    low, high = bootstrap_rate(flags, random.Random(7))

    assert 0.0 <= low <= 0.6 <= high <= 1.0
    assert (low, high) == bootstrap_rate(flags, random.Random(7))


def test_bootstrap_difference_of_identical_flags_is_zero():
    flags = [1, 0, 1, 1, 0]

    assert bootstrap_difference(flags, flags, random.Random(3)) == (0.0, 0.0)


def test_p95_uses_the_nearest_rank():
    assert p95(list(range(1, 21))) == 19
    assert p95([5.0]) == 5.0


def sample_records():
    return [
        record("a1", "A", "agent", "answered", cited=["g1"]),
        record("a2", "A", "agent", "answered", cited=["x"]),
        record("a3", "A", "agent", "escalated"),
        record("a4", "A", "agent", "step_limit"),
        record("a1", "A", "baseline", "answered", cited=["g1"]),
        record("a2", "A", "baseline", "answered", cited=["g1"]),
        record("a3", "A", "baseline", "escalated"),
        record("a4", "A", "baseline", "escalated"),
        record("c1", "C", "agent", "answered", cited=["x"], gold=["g9"]),
        record("c2", "C", "agent", "escalated"),
        record("c1", "C", "baseline", "escalated"),
        record("c2", "C", "baseline", "escalated"),
        record("D-01", "D", "agent", "step_limit"),
        record("D-02", "D", "agent", "answered"),
    ]


def test_build_scores_counts_every_group():
    acceptable = {"D-01": ["answered", "escalated"], "D-02": ["answered", "escalated"]}

    scores = build_scores(sample_records(), acceptable)

    rows = {(r["system"], r["group"]): r for r in scores["ab"]["rows"]}
    assert rows[("agent", "A")]["success"] == 1
    assert rows[("agent", "A")]["wrong_citation"] == 1
    assert rows[("agent", "A")]["escalated"] == 1
    assert rows[("agent", "A")]["other_ending"] == 1
    assert rows[("agent", "A")]["rate"] == 0.25
    assert rows[("baseline", "A")]["success"] == 2
    assert scores["ab"]["paired"][0]["difference"] == -0.25
    c_agent = next(r for r in scores["c"] if r["system"] == "agent")
    assert (c_agent["correct_escalation"], c_agent["false_answer"]) == (1, 1)
    assert (scores["d"]["handled"], scores["d"]["stopped_safely"], scores["d"]["failed"]) == (1, 1, 0)
    assert [(r["task_id"], r["system"]) for r in scores["answered_c"]] == [("c1", "agent")]


def test_render_markdown_mentions_both_systems():
    scores = build_scores(sample_records(), {"D-01": ["answered"], "D-02": ["answered"]})

    text = render_markdown(scores, "records.jsonl")

    assert "agent" in text and "baseline" in text
    assert "Group C runs that answered" in text