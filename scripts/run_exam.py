"""Run the exam: give every task to the agent and the baseline and record what happened.

This script only records. It does not score anything: scoring is a separate script that
reads the records afterwards, so the scoring rules cannot change what was run.

Group C tasks hide their gold abstracts from search and fetch (MaskedSource below).
Group D tasks are agent-only, because the baseline has no tools to misuse.
Heavy imports (openai, torch, the retriever) live inside main(), so the tests and CI never need them.
"""

import argparse
import json
import logging
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from app.agent import PROMPT_VERSION as AGENT_PROMPT_VERSION
from app.agent import Agent, AgentSettings
from app.baseline import BASELINE_PROMPT_VERSION, Baseline
from app.tools import ToolBox, ToolSettings

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
TASK_FILES = [
    REPO_ROOT / "data" / "exam_tasks_a_and_b.jsonl",
    REPO_ROOT / "data" / "exam_tasks_c_and_d.jsonl",
]
BASELINE_GROUPS = {"A", "B", "C"}
PROMPT_VERSIONS = {"agent": AGENT_PROMPT_VERSION, "baseline": BASELINE_PROMPT_VERSION}


class MaskedSource:
    """Wraps the retriever and hides some documents from search and fetch."""

    def __init__(self, source, masked_ids):
        self._source = source
        self._masked = set(masked_ids)

    def search(self, query: str, top_k: int) -> list[str]:
        # Ask for extra results so the list is still full after the hidden ones are removed.
        ids = self._source.search(query, top_k + len(self._masked))
        return [doc_id for doc_id in ids if doc_id not in self._masked][:top_k]

    def get_document(self, doc_id: str) -> dict | None:
        if doc_id in self._masked:
            return None
        return self._source.get_document(doc_id)


def is_peak_utc(moment: datetime) -> bool:
    """DeepSeek peak hours: 01:00 to 04:00 and 06:00 to 10:00 UTC, Monday to Friday.

    Chinese public holidays are off-peak too, but this function does not know them.
    """
    if moment.weekday() >= 5:
        return False
    return 1 <= moment.hour < 4 or 6 <= moment.hour < 10


def select_tasks(tasks: list[dict], per_group: int | None) -> list[dict]:
    """All tasks, or only the first per_group tasks of each group (for a dry run)."""
    if per_group is None:
        return tasks
    taken: dict[str, int] = {}
    picked = []
    for task in tasks:
        count = taken.get(task["group"], 0)
        if count < per_group:
            picked.append(task)
            taken[task["group"]] = count + 1
    return picked


def run_one(task: dict, system: str, runner, prompt_version: str, model: str) -> dict:
    started_at = datetime.now(timezone.utc)
    clock = time.perf_counter()
    try:
        fields = asdict(runner.run(task["text"]))
    except Exception as error:  # one broken task must not stop the whole exam
        fields = {"status": "runner_error", "error_type": type(error).__name__, "cost_usd": 0.0}
    return {
        "task_id": task["task_id"],
        "group": task["group"],
        "kind": task.get("kind", "claim"),
        "system": system,
        "gold_doc_ids": task.get("gold_doc_ids", []),
        "masked_doc_ids": task.get("masked_doc_ids", []),
        **fields,
        "seconds": round(time.perf_counter() - clock, 3),
        "model": model,
        "prompt_version": prompt_version,
        "started_at_utc": started_at.isoformat(timespec="seconds"),
        "peak_hours": is_peak_utc(started_at),
    }


def build_system(system: str, client, retriever, masked_ids, config: dict, settings: AgentSettings):
    source = MaskedSource(retriever, masked_ids)
    if system == "agent":
        return Agent(client, ToolBox(source, ToolSettings.from_config(config)), settings)
    return Baseline(client, source, settings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the exam tasks against the agent and the baseline.")
    parser.add_argument("--system", choices=["agent", "baseline", "both"], default="both")
    parser.add_argument("--per-group", type=int, default=None, help="only the first N tasks of each group (dry run)")
    parser.add_argument("--label", default="run", help="used in the output file names")
    parser.add_argument("--max-total-cost", type=float, default=1.0, help="stop if the running cost passes this many dollars")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from dotenv import load_dotenv
    from openai import OpenAI

    from app.embedder import load_embedder
    from app.retriever import load_retriever, read_jsonl

    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY not found. Check your .env file.")

    config = json.loads((REPO_ROOT / "config.json").read_text(encoding="utf-8"))
    settings = AgentSettings.from_config(config)
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com", timeout=20)
    retriever = load_retriever(load_embedder())

    tasks = select_tasks([task for path in TASK_FILES for task in read_jsonl(path)], args.per_group)
    systems = ["agent", "baseline"] if args.system == "both" else [args.system]
    plan = [
        (task, system)
        for task in tasks
        for system in systems
        if not (system == "baseline" and task["group"] not in BASELINE_GROUPS)
    ]

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base_name = f"exam_{args.label}_{stamp}"
    results_path = RESULTS_DIR / f"{base_name}.jsonl"
    steps_log_path = RESULTS_DIR / f"{base_name}_agent_steps.log"

    # The agent writes one JSON line per step. Keep them in a file, not on the screen.
    handler = logging.FileHandler(steps_log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    agent_logger = logging.getLogger("agent")
    agent_logger.setLevel(logging.INFO)
    agent_logger.addHandler(handler)
    agent_logger.propagate = False

    print(f"agent prompt {AGENT_PROMPT_VERSION}, baseline prompt {BASELINE_PROMPT_VERSION}")
    print(f"{len(tasks)} tasks, {len(plan)} runs (the baseline skips group D)")
    print(f"records: {results_path}")

    total_cost = 0.0
    with open(results_path, "w", encoding="utf-8", newline="\n") as out:
        for number, (task, system) in enumerate(plan, start=1):
            if total_cost >= args.max_total_cost:
                print(f"stopped: running cost ${total_cost:.4f} passed the limit of ${args.max_total_cost}")
                break
            runner = build_system(system, client, retriever, task.get("masked_doc_ids", []), config, settings)
            record = run_one(task, system, runner, PROMPT_VERSIONS[system], settings.model)
            total_cost += record["cost_usd"]
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{number}/{len(plan)}] {record['task_id']} {system} {record['status']} "
                f"steps={record.get('steps_used', '-')} ${record['cost_usd']:.4f} {record['seconds']:.1f}s"
            )

    print(f"done. total cost at peak prices: ${total_cost:.4f}")


if __name__ == "__main__":
    main()