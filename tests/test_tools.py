import json

import pytest

from app.tools import ToolBox, ToolSettings

SETTINGS = ToolSettings(max_top_k=20, default_top_k=5, snippet_chars=200)
LONG_TEXT = "A" * 300


class FakeSource:
    def __init__(self):
        self.docs = {
            "1": {"doc_id": "1", "title": "Aspirin and heart risk", "text": LONG_TEXT},
            "2": {"doc_id": "2", "title": "Statins", "text": "Short abstract."},
        }
        self.calls = []

    def search(self, query, top_k):
        self.calls.append((query, top_k))
        return list(self.docs)[:top_k]

    def get_document(self, doc_id):
        return self.docs.get(doc_id)


class BrokenSource(FakeSource):
    def search(self, query, top_k):
        raise RuntimeError("secret internal detail")


@pytest.fixture
def source():
    return FakeSource()


@pytest.fixture
def box(source):
    return ToolBox(source, SETTINGS)


def payload(result):
    return json.loads(result.content)


def test_definitions_name_the_three_tools_and_show_the_limit(box):
    names = {d["function"]["name"] for d in box.definitions}
    assert names == {"search_corpus", "fetch_document", "escalate_to_human"}
    search = next(d for d in box.definitions if d["function"]["name"] == "search_corpus")
    assert search["function"]["parameters"]["properties"]["top_k"]["maximum"] == 20


def test_search_returns_ids_titles_and_cut_snippets(box):
    result = box.run("search_corpus", '{"query": "aspirin", "top_k": 2}')

    assert not result.is_error
    first, second = payload(result)["results"]
    assert first == {"doc_id": "1", "title": "Aspirin and heart risk", "snippet": "A" * 200 + "..."}
    assert second["snippet"] == "Short abstract."


def test_search_uses_the_default_top_k_and_a_trimmed_query(box, source):
    box.run("search_corpus", '{"query": "  aspirin  "}')

    assert source.calls == [("aspirin", 5)]


@pytest.mark.parametrize(
    "raw, bad_field",
    [
        ('{"query": "aspirin", "top_k": 500}', "top_k"),
        ('{"query": "aspirin", "top_k": 0}', "top_k"),
        ('{"query": "   "}', "query"),
        ('{"top_k": 3}', "query"),
        ('{"query": "aspirin", "colour": "red"}', "colour"),
        ("not json", "(arguments)"),
    ],
)
def test_bad_search_arguments_are_rejected_before_the_source_is_called(box, source, raw, bad_field):
    result = box.run("search_corpus", raw)

    assert result.error_kind == "invalid_arguments"
    assert bad_field in [d["field"] for d in payload(result)["details"]]
    assert source.calls == []


def test_unknown_tool_lists_the_real_ones(box):
    result = box.run("make_coffee", "{}")

    assert result.error_kind == "unknown_tool"
    assert payload(result)["available_tools"] == ["escalate_to_human", "fetch_document", "search_corpus"]


def test_fetch_returns_the_full_text(box):
    result = box.run("fetch_document", '{"doc_id": "1"}')

    assert payload(result) == {"doc_id": "1", "title": "Aspirin and heart risk", "text": LONG_TEXT}


def test_fetch_of_a_missing_document_is_a_structured_error(box):
    result = box.run("fetch_document", '{"doc_id": "999"}')

    assert result.error_kind == "document_not_found"


def test_escalate_records_the_reason_and_is_not_an_error(box):
    result = box.run("escalate_to_human", '{"reason": "nothing relevant in the corpus"}')

    assert not result.is_error
    assert result.escalation_reason == "nothing relevant in the corpus"
    assert payload(result)["status"] == "escalated"


def test_escalate_needs_a_reason(box):
    result = box.run("escalate_to_human", '{"reason": ""}')

    assert result.error_kind == "invalid_arguments"


def test_a_crashing_source_becomes_tool_failed_without_leaking_details():
    result = ToolBox(BrokenSource(), SETTINGS).run("search_corpus", '{"query": "aspirin"}')

    assert result.error_kind == "tool_failed"
    assert "secret" not in result.content