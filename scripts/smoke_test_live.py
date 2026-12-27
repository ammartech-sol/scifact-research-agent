"""Send exam claims to the live agent and compare the replies with the exam records.

Also reports speed, failures and cost (cost comes from the agent's CloudWatch step logs).
Only groups A and B are sent: the live app cannot hide documents, so group C cannot be repeated.

Run from the repo root after `aws login`:  python -m scripts.smoke_test_live
"""

import json
import math
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_PATH = REPO_ROOT / "data" / "exam_tasks_a_and_b.jsonl"
RESULTS_DIR = REPO_ROOT / "results"
RECORDS_PATH = RESULTS_DIR / "smoke_test_live.jsonl"
REPORT_PATH = RESULTS_DIR / "smoke_test_live.md"

REGION = "us-east-1"
STACK = "scifact-agent"
KEY_PARAMETER = "/scifact-agent/api-key"
TASKS_PER_GROUP = 5
TIMEOUT_SECONDS = 200
FINISHED = {"answered", "escalated"}


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def aws(*args: str) -> str:
    """Run one AWS CLI command and return what it printed."""
    done = subprocess.run(
        ["aws", *args, "--region", REGION],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if done.returncode != 0:
        raise SystemExit(f"aws command failed: {done.stderr.strip()}")
    return done.stdout.strip()


def pick_records(records: list[dict], per_group: int) -> list[dict]:
    """The first few agent records of groups A and B, in the order the exam ran them."""
    picked = []
    for group in ("A", "B"):
        in_group = [r for r in records if r["system"] == "agent" and r["group"] == group]
        picked.extend(in_group[:per_group])
    return picked


def call(url: str, api_key: str | None = None, question: str | None = None) -> tuple[dict | None, str | None, float]:
    """Return (reply, error, seconds). A GET without a question, a POST with one."""
    data, headers = None, {}
    if question is not None:
        data = json.dumps({"question": question}).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-API-Key": api_key}
    request = urllib.request.Request(url, data=data, headers=headers)
    reply, error = None, None
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as failure:
        error = f"HTTP {failure.code}"
    except (urllib.error.URLError, TimeoutError) as failure:
        error = type(failure).__name__
    return reply, error, time.perf_counter() - started


def cites_gold(cited: list[str], gold: list[str]) -> bool:
    return bool(set(cited) & set(gold))


def compare(exam: dict, reply: dict | None, error: str | None, seconds: float) -> dict:
    reply = reply or {}
    return {
        "task_id": exam["task_id"],
        "group": exam["group"],
        "exam_status": exam["status"],
        "live_status": error or reply["status"],
        "exam_correct": cites_gold(exam.get("cited_doc_ids", []), exam["gold_doc_ids"]),
        "live_correct": cites_gold(reply.get("cited_doc_ids", []), exam["gold_doc_ids"]),
        "seconds": round(seconds, 1),
        "trace_id": reply.get("trace_id"),
        "request_failed": error is not None,
    }


def costs_by_trace(messages: list[str]) -> dict[str, float]:
    """Total cost of each request, read from the agent's JSON step lines."""
    costs: dict[str, float] = {}
    for message in messages:
        try:
            line = json.loads(message)
        except json.JSONDecodeError:
            continue
        trace_id = line.get("trace_id")
        costs[trace_id] = max(costs.get(trace_id, 0.0), line.get("cost_total_usd", 0.0))
    return costs


def fetch_costs(function_name: str, since_ms: int, trace_ids: set[str]) -> dict[str, float]:
    """CloudWatch receives log lines with a delay, so look a few times."""
    costs: dict[str, float] = {}
    for _ in range(6):
        time.sleep(10)
        output = aws(
            "logs", "filter-log-events",
            "--log-group-name", f"/aws/lambda/{function_name}",
            "--start-time", str(since_ms),
            "--filter-pattern", '"cost_total_usd"',
            "--query", "events[].message",
            "--output", "json",
        )
        costs = costs_by_trace(json.loads(output))
        if trace_ids <= costs.keys():
            break
    return costs


def percentile(values: list[float], share: float) -> float:
    """Nearest-rank percentile: the smallest value that covers this share of the list."""
    ordered = sorted(values)
    return ordered[math.ceil(share * len(ordered)) - 1]


def build_report(rows: list[dict], wake_seconds: float, run_at: str) -> str:
    total = len(rows)
    seconds = [r["seconds"] for r in rows]
    priced = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    lines = [
        "# Smoke test of the live agent",
        "",
        f"Run {run_at}. {total} exam claims from groups A and B, sent one at a time.",
        "Too few to compare percentages: this checks that the live app behaves like the measured one.",
        "",
        f"- Finished (answered or escalated): {sum(r['live_status'] in FINISHED for r in rows)} of {total}",
        f"- Requests with no reply (HTTP error or timeout): {sum(r['request_failed'] for r in rows)} of {total}",
        f"- Same status as the exam: {sum(r['live_status'] == r['exam_status'] for r in rows)} of {total}",
        f"- Cited a correct abstract: live {sum(r['live_correct'] for r in rows)}, exam {sum(r['exam_correct'] for r in rows)}",
        f"- First call, which wakes the function: {wake_seconds:.1f} s",
        f"- Request time: median {statistics.median(seconds):.1f} s, p95 {percentile(seconds, 0.95):.1f} s "
        f"(with {total} requests, p95 is close to the slowest)",
    ]
    for group in ("A", "B"):
        costs = [r["cost_usd"] for r in rows if r["group"] == group and r["cost_usd"] is not None]
        if costs:
            lines.append(f"- Average cost, group {group}: USD {statistics.mean(costs):.4f}")
    lines.append(f"- Total cost: USD {sum(priced):.4f} (peak prices, from the logs of {len(priced)} requests)")
    lines += ["", "| task | exam | live | exam cited correct | live cited correct | seconds | cost USD |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        cost = "not found" if r["cost_usd"] is None else f"{r['cost_usd']:.4f}"
        lines.append(
            f"| {r['task_id']} | {r['exam_status']} | {r['live_status']} | {'yes' if r['exam_correct'] else 'no'} "
            f"| {'yes' if r['live_correct'] else 'no'} | {r['seconds']} | {cost} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    exam_files = list(RESULTS_DIR.glob("exam_real_*.jsonl"))
    if len(exam_files) != 1:
        raise SystemExit(f"expected one results/exam_real_*.jsonl, found {len(exam_files)}")
    claims = {task["task_id"]: task["text"] for task in read_jsonl(TASKS_PATH)}
    picked = pick_records(read_jsonl(exam_files[0]), TASKS_PER_GROUP)

    url = aws("cloudformation", "describe-stacks", "--stack-name", STACK,
              "--query", "Stacks[0].Outputs[?OutputKey=='AgentUrl'].OutputValue", "--output", "text")
    function_name = aws("cloudformation", "describe-stack-resource", "--stack-name", STACK,
                        "--logical-resource-id", "AgentFunction",
                        "--query", "StackResourceDetail.PhysicalResourceId", "--output", "text")
    api_key = aws("ssm", "get-parameter", "--name", KEY_PARAMETER, "--with-decryption",
                  "--query", "Parameter.Value", "--output", "text")

    since_ms = int(time.time() * 1000) - 60_000
    print("waking the function (this can take over a minute)...")
    _, error, wake_seconds = call(f"{url}health")
    if error:
        raise SystemExit(f"/health failed after {wake_seconds:.0f} s: {error}. Run the script again.")
    print(f"awake after {wake_seconds:.1f} s")

    rows = []
    for number, exam in enumerate(picked, start=1):
        reply, error, seconds = call(f"{url}ask", api_key, claims[exam["task_id"]])
        row = compare(exam, reply, error, seconds)
        rows.append(row)
        print(f"[{number}/{len(picked)}] {row['task_id']} exam={row['exam_status']} "
              f"live={row['live_status']} {row['seconds']}s")

    print("reading costs from the logs...")
    costs = fetch_costs(function_name, since_ms, {r["trace_id"] for r in rows if r["trace_id"]})
    for row in rows:
        row["cost_usd"] = costs.get(row["trace_id"])

    with open(RECORDS_PATH, "w", encoding="utf-8", newline="\n") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    run_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report = build_report(rows, wake_seconds, run_at)
    REPORT_PATH.write_text(report, encoding="utf-8", newline="\n")
    print()
    print(report)


if __name__ == "__main__":
    main()
