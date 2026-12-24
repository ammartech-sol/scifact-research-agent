"""The public web API: /health for the adapter, /ask for the agent."""

import json
import logging
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from app.agent import Agent, AgentSettings
from app.tools import ToolBox, ToolSettings

logger = logging.getLogger("uvicorn.error")

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
MODEL_TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class Services:
    agent: Agent
    api_key: str


def read_secret(ssm, parameter_name: str) -> str:
    response = ssm.get_parameter(Name=parameter_name, WithDecryption=True)
    return response["Parameter"]["Value"]


def build_services() -> Services:
    """Load everything once, at start-up."""
    # Imported here so that tests and CI never need AWS, openai, numpy or torch.
    import boto3
    from openai import OpenAI

    from app.embedder import load_embedder
    from app.retriever import load_retriever

    ssm = boto3.client("ssm", region_name=os.environ["AWS_REGION"])
    deepseek_key = read_secret(ssm, os.environ["DEEPSEEK_KEY_PARAMETER"])
    api_key = read_secret(ssm, os.environ["API_KEY_PARAMETER"])

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    client = OpenAI(
        api_key=deepseek_key,
        base_url="https://api.deepseek.com",
        timeout=MODEL_TIMEOUT_SECONDS,
        max_retries=0,
    )
    toolbox = ToolBox(load_retriever(load_embedder()), ToolSettings.from_config(config))
    return Services(agent=Agent(client, toolbox, AgentSettings.from_config(config)), api_key=api_key)


def log_agent_steps_to_stdout() -> None:
    """Send the agent's JSON step lines to stdout, which Lambda copies to CloudWatch."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    agent_logger = logging.getLogger("agent")
    agent_logger.handlers = [handler]
    agent_logger.setLevel(logging.INFO)
    agent_logger.propagate = False


@asynccontextmanager
async def lifespan(application: FastAPI):
    started = time.perf_counter()
    log_agent_steps_to_stdout()
    application.state.services = build_services()
    logger.info("agent ready in %.1f s", time.perf_counter() - started)
    yield


app = FastAPI(title="scifact-research-agent", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    status: str
    answer: str | None
    cited_doc_ids: list[str]
    escalation_reason: str | None
    steps_used: int
    trace_id: str


def get_services(request: Request) -> Services:
    return request.app.state.services


def require_api_key(
    x_api_key: str | None = Header(default=None),
    services: Services = Depends(get_services),
) -> None:
    # compare_digest takes the same time however many characters match.
    if x_api_key is None or not secrets.compare_digest(x_api_key.encode(), services.api_key.encode()):
        raise HTTPException(status_code=401, detail="missing or wrong API key")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", dependencies=[Depends(require_api_key)])
def ask(request: AskRequest, services: Services = Depends(get_services)) -> AskResponse:
    result = services.agent.run(request.question)
    return AskResponse(
        status=result.status,
        answer=result.answer,
        cited_doc_ids=result.cited_doc_ids,
        escalation_reason=result.escalation_reason,
        steps_used=result.steps_used,
        trace_id=result.trace_id,
    )