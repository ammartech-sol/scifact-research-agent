import json
import logging
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from app.agent import FORMAT_REMINDER, Agent, AgentSettings
from app.tools import ToolBox, ToolSettings

TOOL_SETTINGS = ToolSettings(max_top_k=20, default_top_k=5, snippet_chars=200)
AGENT_SETTINGS = AgentSettings(
    model="deepseek-test",
    max_steps=6,
    max_tool_retries=2,
    max_cost_usd=0.02,
    max_seconds=35,
    max_output_tokens=1500,
    price_cache_hit=0.006,
    price_cache_miss=0.30,
    price_output=1.20,
)


class FakeSource:
    def __init__(self):
        self.docs = {
            "1": {"doc_id": "1", "title": "Aspirin and heart risk", "text": "Aspirin lowers risk."},
            "2": {"doc_id": "2", "title": "Statins", "text": "Statins lower cholesterol."},
        }

    def search(self, query, top_k):
        return list(self.docs)[:top_k]

    def get_document(self, doc_id):
        return self.docs.get(doc_id)


class FakeClient:
    """Replays a list of prepared replies and records every request it receives."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        item = self._replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def usage(prompt=1000, completion=100, hit=0):
    return NS(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_cache_hit_tokens=hit,
        prompt_cache_miss_tokens=prompt - hit,
    )


def tool_call(call_id, name, args):
    return NS(id=call_id, function=NS(name=name, arguments=json.dumps(args)))


def reply(content=None, tool_calls=None, usage_=None):
    message = NS(role="assistant", content=content, tool_calls=tool_calls)
    return NS(model="deepseek-test-1", usage=usage_ or usage(), choices=[NS(message=message)])


def search_call(call_id="c1"):
    return tool_call(call_id, "search_corpus", {"query": "aspirin", "top_k": 2})


def bad_search_call(call_id):
    return tool_call(call_id, "search_corpus", {"query": "aspirin", "top_k": 500})


def final(answer="Aspirin lowers risk.", ids=("1",)):
    return json.dumps({"answer": answer, "cited_doc_ids": list(ids)})


@pytest.fixture
def box():
    return ToolBox(FakeSource(), TOOL_SETTINGS)


def make_agent(replies, box, settings=AGENT_SETTINGS):
    client = FakeClient(replies)
    return Agent(client, box, settings), client


def test_request_uses_the_fixed_model_settings(box):
    agent, client = make_agent([reply(content=final())], box)

    agent.run("a claim")

    request = client.requests[0]
    assert request["model"] == "deepseek-test"
    assert request["temperature"] == 0
    assert request["max_tokens"] == 1500
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert request["tools"] == box.definitions
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][1] == {"role": "user", "content": "a claim"}


def test_search_then_answer_keeps_only_citations_it_actually_saw(box):
    agent, _ = make_agent(
        [reply(tool_calls=[search_call()]), reply(content=final(ids=("1", "999", "1")))], box
    )

    result = agent.run("a claim")

    assert result.status == "answered"
    assert result.answer == "Aspirin lowers risk."
    assert result.cited_doc_ids == ["1"]
    assert result.ignored_citations == ["999"]
    assert result.steps_used == 2


def test_the_whole_assistant_message_is_passed_back(box):
    first = reply(tool_calls=[search_call()])
    agent, client = make_agent([first, reply(content=final())], box)

    agent.run("a claim")

    sent = client.requests[1]["messages"]
    assert any(m is first.choices[0].message for m in sent)


def test_tool_result_goes_back_with_the_matching_call_id(box):
    agent, client = make_agent([reply(tool_calls=[search_call("abc")]), reply(content=final())], box)

    agent.run("a claim")

    last = client.requests[1]["messages"][-1]
    assert last["role"] == "tool"
    assert last["tool_call_id"] == "abc"
    assert "Aspirin and heart risk" in last["content"]


def test_escalation_ends_the_run_at_once(box):
    call = tool_call("c1", "escalate_to_human", {"reason": "no evidence in the corpus"})
    agent, client = make_agent([reply(tool_calls=[call])], box)

    result = agent.run("a claim")

    assert result.status == "escalated"
    assert result.escalation_reason == "no evidence in the corpus"
    assert result.steps_used == 1
    assert len(client.requests) == 1


def test_stops_after_six_steps(box):
    agent, client = make_agent([reply(tool_calls=[search_call(f"c{i}")]) for i in range(6)], box)

    result = agent.run("a claim")

    assert result.status == "step_limit"
    assert result.steps_used == 6
    assert len(client.requests) == 6


def test_the_third_error_from_one_tool_stops_the_run(box):
    agent, client = make_agent([reply(tool_calls=[bad_search_call(f"c{i}")]) for i in range(3)], box)

    result = agent.run("a claim")

    assert result.status == "tool_retry_limit"
    assert result.steps_used == 3
    assert len(client.requests) == 3


def test_two_errors_then_a_good_call_is_allowed(box):
    agent, _ = make_agent(
        [
            reply(tool_calls=[bad_search_call("c1")]),
            reply(tool_calls=[bad_search_call("c2")]),
            reply(tool_calls=[search_call("c3")]),
            reply(content=final()),
        ],
        box,
    )

    result = agent.run("a claim")

    assert result.status == "answered"
    assert result.steps_used == 4


def test_cost_cap_stops_before_the_next_request(box):
    expensive = usage(prompt=100_000)  # about USD 0.03 at the miss price
    agent, client = make_agent([reply(tool_calls=[search_call()], usage_=expensive)], box)

    result = agent.run("a claim")

    assert result.status == "cost_limit"
    assert result.steps_used == 1
    assert len(client.requests) == 1


def test_cost_counts_cache_hits_misses_and_output_separately(box):
    agent, _ = make_agent([reply(content=final(ids=()), usage_=usage(prompt=1000, completion=100, hit=400))], box)

    result = agent.run("a claim")

    # (400 * 0.006 + 600 * 0.30 + 100 * 1.20) / 1,000,000 = 0.0003024
    assert result.cost_usd == pytest.approx(0.0003024, abs=1e-6)
    assert result.input_tokens == 1000
    assert result.output_tokens == 100


def test_a_failing_model_call_becomes_model_error(box):
    agent, _ = make_agent([RuntimeError("network down")], box)

    result = agent.run("a claim")

    assert result.status == "model_error"


def test_one_bad_final_format_gets_a_reminder_and_recovers(box):
    agent, client = make_agent([reply(content="I think yes."), reply(content=final())], box)

    result = agent.run("a claim")

    assert result.status == "answered"
    assert result.steps_used == 2
    assert client.requests[1]["messages"][-1] == {"role": "user", "content": FORMAT_REMINDER}


def test_two_bad_final_formats_stop_the_run(box):
    agent, _ = make_agent([reply(content="I think yes."), reply(content="Still prose.")], box)

    result = agent.run("a claim")

    assert result.status == "bad_final_format"
    assert result.steps_used == 2


def test_a_json_code_fence_is_accepted(box):
    agent, _ = make_agent([reply(content="```json\n" + final(ids=()) + "\n```")], box)

    result = agent.run("a claim")

    assert result.status == "answered"


def test_time_limit_stops_before_any_request(box):
    agent, client = make_agent([reply(content=final())], box, replace(AGENT_SETTINGS, max_seconds=0))

    result = agent.run("a claim")

    assert result.status == "time_limit"
    assert result.steps_used == 0
    assert client.requests == []


def test_one_json_log_line_per_step_with_hashes_not_raw_arguments(box, caplog):
    caplog.set_level(logging.INFO, logger="agent")
    agent, _ = make_agent([reply(tool_calls=[search_call()]), reply(content=final())], box)

    result = agent.run("a claim")

    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "agent"]
    assert [line["step"] for line in lines] == [1, 2]
    assert {line["trace_id"] for line in lines} == {result.trace_id}
    assert lines[0]["tools"] == ["search_corpus"]
    assert len(lines[0]["args_hashes"]) == 1
    assert lines[0]["model"] == "deepseek-test-1"
    assert lines[1]["outcome"] == "answered"
    assert "aspirin" not in caplog.text