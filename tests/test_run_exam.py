import json
from datetime import datetime, timezone

import pytest

from app.agent import AgentResult
from scripts.run_exam import MaskedSource, is_peak_utc, run_one, select_tasks


class FakeSource:
    def __init__(self):
        self.requested = []
        self.docs = {str(n): {"doc_id": str(n), "title": f"Title {n}", "text": f"Text {n}"} for n in range(1, 11)}

    def search(self, query, top_k):
        self.requested.append(top_k)
        return list(self.docs)[:top_k]

    def get_document(self, doc_id):
        return self.docs.get(doc_id)


class FakeRunner:
    def __init__(self, outcome):
        self.outcome = outcome

    def run(self, text):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def make_result():
    return AgentResult(
        trace_id="t1",
        status="answered",
        answer="It helps.",
        cited_doc_ids=["7"],
        ignored_citations=[],
        escalation_reason=None,
        steps_used=3,
        cost_usd=0.001,
        input_tokens=900,
        output_tokens=80,
    )


def test_masked_search_drops_hidden_ids_and_keeps_the_order():
    source = MaskedSource(FakeSource(), ["2", "4"])

    assert source.search("q", 5) == ["1", "3", "5", "6", "7"]


def test_masked_search_asks_for_extra_results_so_the_list_stays_full():
    inner = FakeSource()

    MaskedSource(inner, ["2", "4"]).search("q", 5)

    assert inner.requested == [7]


def test_masked_documents_cannot_be_fetched():
    source = MaskedSource(FakeSource(), ["2"])

    assert source.get_document("2") is None
    assert source.get_document("3")["title"] == "Title 3"


def test_no_hidden_ids_changes_nothing():
    inner = FakeSource()

    assert MaskedSource(inner, []).search("q", 3) == ["1", "2", "3"]
    assert inner.requested == [3]


@pytest.mark.parametrize(
    "moment, expected",
    [
        (datetime(2026, 12, 21, 7, tzinfo=timezone.utc), True),  # Monday 07:00 UTC
        (datetime(2026, 12, 21, 5, tzinfo=timezone.utc), False),  # between the two peak windows
        (datetime(2026, 12, 21, 10, tzinfo=timezone.utc), False),  # the window ends at 10:00
        (datetime(2026, 12, 26, 7, tzinfo=timezone.utc), False),  # Saturday
        (datetime(2026, 12, 23, 2, tzinfo=timezone.utc), True),  # Wednesday 02:00 UTC
    ],
)
def test_peak_hours(moment, expected):
    assert is_peak_utc(moment) is expected


def test_select_tasks_takes_the_first_n_of_each_group():
    tasks = [{"task_id": t, "group": t[0]} for t in ["A-1", "A-2", "A-3", "B-1", "B-2"]]

    picked = select_tasks(tasks, 2)

    assert [t["task_id"] for t in picked] == ["A-1", "A-2", "B-1", "B-2"]
    assert select_tasks(tasks, None) == tasks


def test_run_one_builds_a_complete_json_record():
    task = {"task_id": "A-1", "group": "A", "gold_doc_ids": ["7"], "text": "claim"}

    record = run_one(task, "agent", FakeRunner(make_result()), "abc123", "deepseek-test-1")

    assert record["task_id"] == "A-1"
    assert record["system"] == "agent"
    assert record["status"] == "answered"
    assert record["gold_doc_ids"] == ["7"]
    assert record["masked_doc_ids"] == []
    assert record["prompt_version"] == "abc123"
    assert record["cost_usd"] == 0.001
    assert isinstance(record["peak_hours"], bool)
    json.dumps(record)  # must be writable as one JSON line


def test_run_one_survives_an_unexpected_error():
    task = {"task_id": "C-1", "group": "C", "text": "claim"}

    record = run_one(task, "baseline", FakeRunner(RuntimeError("boom")), "abc123", "deepseek-test-1")

    assert record["status"] == "runner_error"
    assert record["error_type"] == "RuntimeError"
    assert record["cost_usd"] == 0.0