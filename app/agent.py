"""The agent loop: ask the model, run the tools it picks, repeat until it stops.

Safety limits (all from config.json): a step limit, a per-tool error limit, a cost cap and a
time limit. Every problem ends the run with a named status instead of an exception.
This file never imports openai, numpy or the retriever: the model client is passed in, so the
tests use a fake one and CI needs no extra packages.
"""

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.tools import ToolBox

logger = logging.getLogger("agent")

SYSTEM_PROMPT = """You are a research assistant that checks scientific claims against a fixed corpus of abstracts.

Use search_corpus to find abstracts. Use fetch_document to read one in full when its snippet is not enough.
search_corpus always returns documents, even when nothing relevant exists, so judge relevance from the titles and snippets.
If the corpus does not contain evidence about the claim, call escalate_to_human with a short reason. Do not guess.

When you have enough evidence, reply with ONLY a JSON object, no other text:
{"answer": "...", "cited_doc_ids": ["..."]}
"answer" is 2 to 4 sentences saying what the cited abstracts say about the claim.
"cited_doc_ids" lists only doc_ids that you saw in tool results and that support the answer."""

FORMAT_REMINDER = (
    'Your reply was not valid. Reply with ONLY a JSON object like '
    '{"answer": "...", "cited_doc_ids": ["..."]}, or call a tool.'
)

PROMPT_VERSION = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]
MAX_FORMAT_RETRIES = 1


@dataclass(frozen=True)
class AgentSettings:
    model: str
    max_steps: int
    max_tool_retries: int
    max_cost_usd: float
    max_seconds: float
    max_output_tokens: int
    price_cache_hit: float
    price_cache_miss: float
    price_output: float

    @classmethod
    def from_config(cls, config: dict) -> "AgentSettings":
        agent = config["agent"]
        prices = agent["prices_per_million_usd"]
        return cls(
            model=agent["model"],
            max_steps=agent["max_steps"],
            max_tool_retries=agent["max_tool_retries"],
            max_cost_usd=agent["max_cost_usd"],
            max_seconds=agent["max_seconds"],
            max_output_tokens=agent["max_output_tokens"],
            price_cache_hit=prices["cache_hit"],
            price_cache_miss=prices["cache_miss"],
            price_output=prices["output"],
        )


@dataclass(frozen=True)
class AgentResult:
    trace_id: str
    status: str  # answered, escalated, step_limit, cost_limit, time_limit, tool_retry_limit, bad_final_format, model_error
    answer: str | None
    cited_doc_ids: list[str]  # only ids that appeared in this run's tool results
    ignored_citations: list[str]  # ids the model cited that it never saw
    escalation_reason: str | None
    steps_used: int
    cost_usd: float
    input_tokens: int
    output_tokens: int


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1, max_length=3000)
    cited_doc_ids: list[str] = Field(max_length=20)


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _strip_code_fence(text: str) -> str:
    """Models sometimes wrap JSON in a ```json fence even when told not to."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def _doc_ids_in(content: str) -> set[str]:
    """Collect the doc_ids in a successful search_corpus or fetch_document result."""
    data = json.loads(content)
    ids = {item["doc_id"] for item in data.get("results", [])}
    if "doc_id" in data:
        ids.add(data["doc_id"])
    return ids


class Agent:
    def __init__(self, client, toolbox: ToolBox, settings: AgentSettings):
        self._client = client
        self._tools = toolbox
        self._settings = settings

    def _price(self, usage) -> tuple[int, int, float]:
        if usage is None:
            raise ValueError("the response has no usage data, so the cost cannot be tracked")
        s = self._settings
        prompt = usage.prompt_tokens or 0
        completion = usage.completion_tokens or 0
        hit = getattr(usage, "prompt_cache_hit_tokens", None)
        miss = getattr(usage, "prompt_cache_miss_tokens", None)
        if hit is None or miss is None:
            hit, miss = 0, prompt  # unknown split: charge everything at the higher miss price
        dollars = (hit * s.price_cache_hit + miss * s.price_cache_miss + completion * s.price_output) / 1_000_000
        return prompt, completion, dollars

    def _log(self, level: str, **fields) -> None:
        line = {"level": level, "prompt_version": PROMPT_VERSION, **fields}
        logger.log(getattr(logging, level), json.dumps(line, ensure_ascii=False))

    def run(self, claim: str) -> AgentResult:
        s = self._settings
        trace_id = str(uuid.uuid4())
        started = time.monotonic()
        messages: list = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": claim},
        ]
        seen_ids: set[str] = set()
        tool_errors: dict[str, int] = {}
        format_errors = 0
        total_cost = 0.0
        total_in = 0
        total_out = 0

        def finish(status, steps, answer=None, cited=(), ignored=(), reason=None) -> AgentResult:
            return AgentResult(
                trace_id=trace_id,
                status=status,
                answer=answer,
                cited_doc_ids=list(cited),
                ignored_citations=list(ignored),
                escalation_reason=reason,
                steps_used=steps,
                cost_usd=round(total_cost, 6),
                input_tokens=total_in,
                output_tokens=total_out,
            )

        for step in range(1, s.max_steps + 1):
            if total_cost >= s.max_cost_usd:
                self._log("ERROR", trace_id=trace_id, step=step, outcome="cost_limit", cost_total_usd=round(total_cost, 6))
                return finish("cost_limit", step - 1)
            if time.monotonic() - started >= s.max_seconds:
                self._log("ERROR", trace_id=trace_id, step=step, outcome="time_limit", cost_total_usd=round(total_cost, 6))
                return finish("time_limit", step - 1)

            model_started = time.perf_counter()
            try:
                response = self._client.chat.completions.create(
                    model=s.model,
                    messages=messages,
                    tools=self._tools.definitions,
                    temperature=0,
                    max_tokens=s.max_output_tokens,
                    extra_body={"thinking": {"type": "disabled"}},
                )
                step_in, step_out, step_cost = self._price(response.usage)
                message = response.choices[0].message
            except Exception:
                logger.exception("model call failed")
                self._log("ERROR", trace_id=trace_id, step=step, outcome="model_error", cost_total_usd=round(total_cost, 6))
                return finish("model_error", step)
            model_ms = round((time.perf_counter() - model_started) * 1000)

            total_in += step_in
            total_out += step_out
            total_cost += step_cost
            messages.append(message)  # the whole assistant message, exactly as received

            base = {
                "trace_id": trace_id,
                "step": step,
                "model": getattr(response, "model", None) or s.model,
                "model_ms": model_ms,
                "input_tokens": step_in,
                "output_tokens": step_out,
                "cost_usd": round(step_cost, 6),
                "cost_total_usd": round(total_cost, 6),
            }

            if message.tool_calls:
                tool_started = time.perf_counter()
                names: list[str] = []
                hashes: list[str] = []
                had_error = False
                escalation = None
                for call in message.tool_calls:
                    name = call.function.name
                    raw = call.function.arguments or ""
                    outcome = self._tools.run(name, raw)
                    names.append(name)
                    hashes.append(_short_hash(raw))
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": outcome.content})
                    if outcome.is_error:
                        had_error = True
                        tool_errors[name] = tool_errors.get(name, 0) + 1
                    else:
                        seen_ids |= _doc_ids_in(outcome.content)
                    if outcome.escalation_reason:
                        escalation = outcome.escalation_reason
                        break
                tool_ms = round((time.perf_counter() - tool_started) * 1000)
                detail = {"tools": names, "args_hashes": hashes, "tool_ms": tool_ms}

                if escalation:
                    self._log("INFO", **base, **detail, outcome="escalated")
                    return finish("escalated", step, reason=escalation)
                if max(tool_errors.values(), default=0) > s.max_tool_retries:
                    self._log("ERROR", **base, **detail, outcome="tool_retry_limit")
                    return finish("tool_retry_limit", step)
                self._log("WARNING" if had_error else "INFO", **base, **detail, outcome=None)
                continue

            try:
                final = FinalAnswer.model_validate_json(_strip_code_fence(message.content or ""))
            except ValidationError:
                format_errors += 1
                if format_errors > MAX_FORMAT_RETRIES:
                    self._log("ERROR", **base, tools=[], args_hashes=[], outcome="bad_final_format")
                    return finish("bad_final_format", step)
                messages.append({"role": "user", "content": FORMAT_REMINDER})
                self._log("WARNING", **base, tools=[], args_hashes=[], outcome=None)
                continue

            cited_once = list(dict.fromkeys(final.cited_doc_ids))
            cited = [d for d in cited_once if d in seen_ids]
            ignored = [d for d in cited_once if d not in seen_ids]
            self._log("INFO", **base, tools=[], args_hashes=[], outcome="answered")
            return finish("answered", step, answer=final.answer, cited=cited, ignored=ignored)

        self._log("ERROR", trace_id=trace_id, step=s.max_steps, outcome="step_limit", cost_total_usd=round(total_cost, 6))
        return finish("step_limit", s.max_steps)