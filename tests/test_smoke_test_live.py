import json

from scripts.smoke_test_live import build_report, compare, costs_by_trace, percentile, pick_records


def record(task_id, group, system="agent", status="answered"):
    return {"task_id": task_id, "group": group, "system": system, "status": status,
            "cited_doc_ids": ["1"], "gold_doc_ids": ["1"]}


def test_only_agent_records_of_groups_a_and_b_are_picked():
    records = [record("b1", "B"), record("a1", "A", "baseline"), record("a2", "A"),
               record("a3", "A"), record("c1", "C")]

    assert [r["task_id"] for r in pick_records(records, 1)] == ["a2", "b1"]


def test_a_reply_citing_a_gold_abstract_counts_as_correct():
    reply = {"status": "answered", "cited_doc_ids": ["9", "1"], "trace_id": "t"}

    row = compare(record("a1", "A"), reply, None, 2.34)

    assert (row["live_status"], row["live_correct"], row["seconds"]) == ("answered", True, 2.3)


def test_a_failed_request_keeps_the_error_as_its_status():
    row = compare(record("a1", "A"), None, "HTTP 502", 60.0)

    assert (row["live_status"], row["live_correct"], row["request_failed"]) == ("HTTP 502", False, True)


def test_cost_is_the_highest_running_total_of_each_request():
    messages = [json.dumps({"trace_id": "t", "cost_total_usd": 0.001}),
                json.dumps({"trace_id": "t", "cost_total_usd": 0.003}), "not json"]

    assert costs_by_trace(messages) == {"t": 0.003}


def test_percentile_uses_the_nearest_rank():
    assert percentile([5.0, 1.0, 3.0, 2.0, 4.0], 0.5) == 3.0
    assert percentile([float(n) for n in range(1, 11)], 0.95) == 10.0


def test_the_report_counts_statuses_and_shows_a_missing_cost():
    row = compare(record("a1", "A"), {"status": "step_limit", "cited_doc_ids": []}, None, 8.0)
    row["cost_usd"] = None

    report = build_report([row], wake_seconds=20.0, run_at="now")

    assert "Finished (answered or escalated): 0 of 1" in report
    assert "| a1 | answered | step_limit | yes | no | 8.0 | not found |" in report
