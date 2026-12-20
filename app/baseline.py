"""The fair opponent for the agent: search once, read the top 5 abstracts, answer or abstain.

It uses the same model, settings, cost code and result type as the agent. The prompt below
was fixed before any result existed and must not change once the first exam run starts.
It never imports openai, numpy or the retriever: the model client and the document source
are passed in, so the tests use fakes and CI needs no extra packages.
"""

import hashlib
import logging
import uuid

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.agent import MAX_FORMAT_RETRIES, Agent, AgentResult, AgentSettings, _strip_code_fence

logger = logging.getLogger("baseline")

BASELINE_TOP_K = 5

BASELINE_PROMPT = """You are a research assistant that checks scientific claims against abstracts.

You are given a claim and the full text of up to 5 abstracts, each marked with a doc_id.
Decide whether the abstracts contain evidence that bears on the claim. Do not guess.

If they do, reply with ONLY a JSON object, no other text:
{"insufficient_evidence": false, "answer": "...", "cited_doc_ids": ["..."]}
"answer" is 2 to 4 sentences saying what the cited abstracts say about the claim.
"cited_doc_ids" lists only doc_ids shown to you that support the answer.

If they do not, reply with ONLY this JSON object, no other text:
{"insufficient_evidence": true, "answer": "", "cited_doc_ids": []}"""

FORMAT_REMINDER = (
    "Your reply was not valid. Reply with ONLY a JSON object like "
    '{"insufficient_evidence": false, "answer": "...", "cited_doc_ids": ["..."]}.'
)

BASELINE_PROMPT_VERSION = hashlib.sha256(BASELINE_PROMPT.encode("utf-8")).hexdigest()[:12]


class BaselineReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    insufficient_evidence: bool
    answer: str = Field(max_length=3000)
    cited_doc_ids: list[str] = Field(max_length=20)

    @model_validator(mode="after")
    def _answer_needed_unless_abstaining(self) -> "BaselineReply":
        if not self.insufficient_evidence and not self.answer.strip():
            raise ValueError("an answer is required unless insufficient_evidence is true")
        return self


class Baseline:
    def __init__(self, client, source, settings: AgentSettings):
        self._client = client
        self._source = source  # needs search(query, top_k) -> ids and get_document(doc_id) -> dict or None
        self._settings = settings
        # The agent's own cost code, so both systems are priced identically.
        self._pricing = Agent(None, None, settings)

    def _top_documents(self, claim: str) -> list[dict]:
        documents = []
        for doc_id in self._source.search(claim, BASELINE_TOP_K):
            document = self._source.get_document(doc_id)
            if document is not None:
                documents.append(document)
        return documents

    @staticmethod
    def _render(claim: str, documents: list[dict]) -> str:
        blocks = [f"[doc_id: {d['doc_id']}] {d['title']}\n{d['text']}" for d in documents]
        return f"Claim: {claim}\n\nAbstracts:\n\n" + "\n\n".join(blocks)

    def run(self, claim: str) -> AgentResult:
        s = self._settings
        trace_id = str(uuid.uuid4())
        documents = self._top_documents(claim)
        shown_ids = {d["doc_id"] for d in documents}
        messages: list = [
            {"role": "system", "content": BASELINE_PROMPT},
            {"role": "user", "content": self._render(claim, documents)},
        ]
        total_cost = 0.0
        total_in = 0
        total_out = 0

        def finish(status, calls, answer=None, cited=(), ignored=(), reason=None) -> AgentResult:
            return AgentResult(
                trace_id=trace_id,
                status=status,
                answer=answer,
                cited_doc_ids=list(cited),
                ignored_citations=list(ignored),
                escalation_reason=reason,
                steps_used=calls,
                cost_usd=round(total_cost, 6),
                input_tokens=total_in,
                output_tokens=total_out,
            )

        for call_number in range(1, MAX_FORMAT_RETRIES + 2):
            try:
                response = self._client.chat.completions.create(
                    model=s.model,
                    messages=messages,
                    temperature=0,
                    max_tokens=s.max_output_tokens,
                    extra_body={"thinking": {"type": "disabled"}},
                )
                call_in, call_out, call_cost = self._pricing._price(response.usage)
                message = response.choices[0].message
            except Exception:
                logger.exception("baseline model call failed")
                return finish("model_error", call_number)

            total_in += call_in
            total_out += call_out
            total_cost += call_cost
            messages.append(message)

            try:
                reply = BaselineReply.model_validate_json(_strip_code_fence(message.content or ""))
            except ValidationError:
                if call_number > MAX_FORMAT_RETRIES:
                    return finish("bad_final_format", call_number)
                messages.append({"role": "user", "content": FORMAT_REMINDER})
                continue

            if reply.insufficient_evidence:
                return finish("escalated", call_number, reason="insufficient evidence")
            cited_once = list(dict.fromkeys(reply.cited_doc_ids))
            cited = [d for d in cited_once if d in shown_ids]
            ignored = [d for d in cited_once if d not in shown_ids]
            return finish("answered", call_number, answer=reply.answer, cited=cited, ignored=ignored)

        return finish("bad_final_format", MAX_FORMAT_RETRIES + 1)  # safety net, the loop always returns