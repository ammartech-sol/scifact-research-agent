"""The three tools the agent can call, with strict checks on every argument.

The model sends arguments as JSON text. Nothing from the model is trusted: each call is
parsed and validated, and any problem goes back to the model as a structured error so it
can fix its next call. This file never imports numpy, torch or the retriever, so the tests
can run in CI with a fake document source.
"""

import json
import logging
from dataclasses import dataclass
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

logger = logging.getLogger(__name__)

SEARCH_CORPUS = "search_corpus"
FETCH_DOCUMENT = "fetch_document"
ESCALATE_TO_HUMAN = "escalate_to_human"

SearchText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
DocId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class DocumentSource(Protocol):
    """Anything that can search and look up documents (the real retriever, or a test fake)."""

    def search(self, query: str, top_k: int) -> list[str]: ...

    def get_document(self, doc_id: str) -> dict | None: ...


@dataclass(frozen=True)
class ToolSettings:
    max_top_k: int
    default_top_k: int
    snippet_chars: int

    @classmethod
    def from_config(cls, config: dict) -> "ToolSettings":
        tools = config["tools"]
        return cls(
            max_top_k=tools["max_top_k"],
            default_top_k=tools["default_top_k"],
            snippet_chars=tools["snippet_chars"],
        )


@dataclass(frozen=True)
class ToolResult:
    content: str  # JSON text, sent back to the model as the tool message
    error_kind: str | None = None  # set when the call failed
    escalation_reason: str | None = None  # set when the model asked for a human

    @property
    def is_error(self) -> bool:
        return self.error_kind is not None


class FetchDocumentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: DocId = Field(description="A doc_id taken from a search_corpus result.")


class EscalateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: Reason = Field(description="One or two sentences on why a human is needed.")


def _search_args_model(settings: ToolSettings) -> type[BaseModel]:
    # Built inside a function because the top_k limits come from config.json.
    class SearchCorpusArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

        query: SearchText = Field(description="Plain-language search text.")
        top_k: int = Field(
            default=settings.default_top_k,
            ge=1,
            le=settings.max_top_k,
            description=f"How many documents to return, from 1 to {settings.max_top_k}.",
        )

    return SearchCorpusArgs


def _dump(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _error(kind: str, message: str, **extra: object) -> ToolResult:
    return ToolResult(content=_dump({"error": kind, "message": message, **extra}), error_kind=kind)


def _definition(name: str, description: str, model: type[BaseModel]) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": model.model_json_schema()},
    }


class ToolBox:
    def __init__(self, source: DocumentSource, settings: ToolSettings):
        self._source = source
        self._settings = settings
        search_model = _search_args_model(settings)
        self._models: dict[str, type[BaseModel]] = {
            SEARCH_CORPUS: search_model,
            FETCH_DOCUMENT: FetchDocumentArgs,
            ESCALATE_TO_HUMAN: EscalateArgs,
        }
        self._handlers = {
            SEARCH_CORPUS: self._search,
            FETCH_DOCUMENT: self._fetch,
            ESCALATE_TO_HUMAN: self._escalate,
        }
        # This list goes to the model with every request.
        self.definitions: list[dict] = [
            _definition(
                SEARCH_CORPUS,
                "Search the corpus of scientific abstracts. Returns up to top_k documents, best "
                "first, each with doc_id, title and the start of the abstract. It always returns "
                "documents, even when nothing relevant exists, so judge relevance from the titles "
                "and snippets.",
                search_model,
            ),
            _definition(
                FETCH_DOCUMENT,
                "Return the full title and abstract of one document, using a doc_id from a "
                "search_corpus result.",
                FetchDocumentArgs,
            ),
            _definition(
                ESCALATE_TO_HUMAN,
                "Stop and hand the question to a human. Use it when the corpus does not contain "
                "the evidence needed or the request cannot be done with these tools.",
                EscalateArgs,
            ),
        ]

    def run(self, name: str, raw_arguments: str) -> ToolResult:
        """Check and run one tool call. Never raises: every problem becomes a structured error."""
        handler = self._handlers.get(name)
        if handler is None:
            return _error(
                "unknown_tool", f"There is no tool named {name!r}.", available_tools=sorted(self._handlers)
            )
        try:
            args = self._models[name].model_validate_json(raw_arguments)
        except ValidationError as exc:
            details = [
                {"field": ".".join(str(part) for part in err["loc"]) or "(arguments)", "problem": err["msg"]}
                for err in exc.errors()
            ]
            return _error(
                "invalid_arguments", "The arguments were rejected. Fix them and call again.", details=details
            )
        try:
            return handler(args)
        except Exception:
            logger.exception("tool %s failed", name)
            return _error("tool_failed", "The tool failed. You may try again or escalate.")

    def _snippet(self, text: str) -> str:
        limit = self._settings.snippet_chars
        return text if len(text) <= limit else text[:limit].rstrip() + "..."

    def _search(self, args: BaseModel) -> ToolResult:
        results = []
        for doc_id in self._source.search(args.query, args.top_k):
            doc = self._source.get_document(doc_id)
            results.append({"doc_id": doc_id, "title": doc["title"], "snippet": self._snippet(doc["text"])})
        return ToolResult(content=_dump({"results": results}))

    def _fetch(self, args: FetchDocumentArgs) -> ToolResult:
        doc = self._source.get_document(args.doc_id)
        if doc is None:
            return _error(
                "document_not_found",
                f"No document has the id {args.doc_id!r}. Use a doc_id from a search_corpus result.",
            )
        return ToolResult(content=_dump({"doc_id": doc["doc_id"], "title": doc["title"], "text": doc["text"]}))

    def _escalate(self, args: EscalateArgs) -> ToolResult:
        return ToolResult(
            content=_dump({"status": "escalated", "reason": args.reason}), escalation_reason=args.reason
        )