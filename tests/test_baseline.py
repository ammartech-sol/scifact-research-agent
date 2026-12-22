import pytest
from types import SimpleNamespace

from app.agent import AgentSettings
from app.baseline import BASELINE_TOP_K, FORMAT_REMINDER, Baseline

SETTINGS = AgentSettings(
    model="deepseek-test-1",
    max_steps=6,
    max_tool_retries=2,
    max_cost_usd=0.02,
    max_seconds=35,
    max_output_tokens=1500,
    price_cache_hit=0.006,
    price_cache_miss=0.30,
    price_output=1.20,
)

ANSWER = '{"insufficient_evidence": false, "answer": "It helps.", "cited_doc_ids": ["1", "999"]}'
ABSTAIN = '{"insufficient_evidence": true, "answer": "", "cited_doc_ids": []}'


class FakeSource:
    def __init__(self):
        self.docs = {str(n): {"doc_id": str(n), "title": f"Title {n}", "text": f"Text {n}"} for n in range(1, 9)}

    def search(self, query, top_k):
        return list(self.docs)[:top_k]

    def get_document(self, doc_id):
        return self.docs.get(doc_id)


class FakeClient:
    """Plays back a list of replies. A reply that is an Exception is raised instead."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=100,
            prompt_cache_hit_tokens=0,
            prompt_cache_miss_tokens=1000,
        )
        message = SimpleNamespace(content=reply, tool_calls=None)
        return SimpleNamespace(model="deepseek-test-1", usage=usage, choices=[SimpleNamespace(message=message)])


def make(replies):
    client = FakeClient(replies)
    return Baseline(client, FakeSource(), SETTINGS), client


def test_answer_keeps_only_ids_it_was_shown():
    baseline, client = make([ANSWER])

    result = baseline.run("aspirin helps")

    assert result.status == "answered"
    assert result.cited_doc_ids == ["1"]
    assert result.ignored_citations == ["999"]
    assert result.steps_used == 1
    prompt = client.calls[0]["messages"][1]["content"]
    assert f"[doc_id: {BASELINE_TOP_K}]" in prompt
    assert f"[doc_id: {BASELINE_TOP_K + 1}]" not in prompt


def test_abstaining_counts_as_an_escalation():
    baseline, _ = make([ABSTAIN])

    result = baseline.run("aspirin helps")

    assert result.status == "escalated"
    assert result.escalation_reason == "insufficient evidence"
    assert result.cited_doc_ids == []


def test_one_format_reminder_then_a_good_reply():
    baseline, client = make(["not json", ANSWER])

    result = baseline.run("aspirin helps")

    assert result.status == "answered"
    assert result.steps_used == 2
    assert client.calls[1]["messages"][-1] == {"role": "user", "content": FORMAT_REMINDER}


def test_two_bad_replies_end_the_run():
    baseline, client = make(["not json", "still not json"])

    result = baseline.run("aspirin helps")

    assert result.status == "bad_final_format"
    assert result.steps_used == 2
    assert len(client.calls) == 2


def test_model_failure_ends_the_run_with_a_status():
    baseline, _ = make([RuntimeError("boom")])

    result = baseline.run("aspirin helps")

    assert result.status == "model_error"


def test_request_uses_the_same_settings_as_the_agent_and_no_tools():
    baseline, client = make([ABSTAIN])

    baseline.run("aspirin helps")

    call = client.calls[0]
    assert call["model"] == "deepseek-test-1"
    assert call["temperature"] == 0
    assert call["max_tokens"] == 1500
    assert call["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "tools" not in call


def test_cost_is_priced_at_the_miss_and_output_rates():
    baseline, _ = make([ABSTAIN])

    result = baseline.run("aspirin helps")

    # 1000 miss tokens at 0.30 and 100 output tokens at 1.20, per million
    assert result.cost_usd == pytest.approx(0.00042)
    assert result.input_tokens == 1000
    assert result.output_tokens == 100