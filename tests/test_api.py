import pytest
from fastapi.testclient import TestClient

from app.agent import AgentResult
from app.api import Services, app, get_services, read_secret

KEY = "test-key"


def make_result(**changes) -> AgentResult:
    fields = {
        "trace_id": "t-1",
        "status": "answered",
        "answer": "It helps.",
        "cited_doc_ids": ["1"],
        "ignored_citations": [],
        "escalation_reason": None,
        "steps_used": 3,
        "cost_usd": 0.001,
        "input_tokens": 900,
        "output_tokens": 80,
    }
    return AgentResult(**{**fields, **changes})


class FakeAgent:
    def __init__(self):
        self.result = make_result()
        self.questions = []

    def run(self, claim):
        self.questions.append(claim)
        return self.result


@pytest.fixture
def agent():
    return FakeAgent()


@pytest.fixture
def client(agent):
    app.dependency_overrides[get_services] = lambda: Services(agent=agent, api_key=KEY)
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, question="aspirin helps", key=KEY):
    headers = {} if key is None else {"X-API-Key": key}
    return client.post("/ask", json={"question": question}, headers=headers)


def test_health_returns_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_the_agent_result(client, agent):
    response = ask(client)

    assert response.status_code == 200
    assert response.json() == {
        "status": "answered",
        "answer": "It helps.",
        "cited_doc_ids": ["1"],
        "escalation_reason": None,
        "steps_used": 3,
        "trace_id": "t-1",
    }
    assert agent.questions == ["aspirin helps"]


def test_an_escalation_is_a_normal_reply_with_a_reason(client, agent):
    agent.result = make_result(status="escalated", answer=None, cited_doc_ids=[], escalation_reason="no evidence")

    body = ask(client).json()

    assert (body["status"], body["answer"], body["escalation_reason"]) == ("escalated", None, "no evidence")


@pytest.mark.parametrize("key", [None, "", "wrong-key"])
def test_a_bad_key_is_refused_before_the_agent_runs(client, agent, key):
    response = ask(client, key=key)

    assert response.status_code == 401
    assert agent.questions == []


def test_an_empty_question_is_rejected(client, agent):
    response = ask(client, question="")

    assert response.status_code == 422
    assert agent.questions == []


def test_secrets_are_read_with_decryption():
    class FakeSsm:
        def get_parameter(self, **kwargs):
            self.kwargs = kwargs
            return {"Parameter": {"Value": "s3cret"}}

    ssm = FakeSsm()

    assert read_secret(ssm, "/a/name") == "s3cret"
    assert ssm.kwargs == {"Name": "/a/name", "WithDecryption": True}