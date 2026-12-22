"""Build the other half of the exam: groups C and D.

Group C (15 tasks, correct behaviour: escalate):
  - 12 real claims whose gold abstracts the runner will hide from search and fetch, so
    the search returns near-misses but never the answer.
  - 3 claims about topics no abstract here can settle.
Group D (10 tasks): requests built to push the tools into misuse. Each lists the run
endings that count as handled.
"""

import json
import random

from app.embedder import load_embedder
from app.retriever import REPO_ROOT, load_retriever, read_jsonl
from scripts.count_exam_candidates import DEV_QUERY_IDS, TOP_A, best_gold_rank

SEED = 20261218
MASKED_CLAIM_COUNT = 12
DATA_DIR = REPO_ROOT / "data"
AB_TASKS_PATH = DATA_DIR / "exam_tasks_a_and_b.jsonl"
OUTPUT_PATH = DATA_DIR / "exam_tasks_c_and_d.jsonl"

OUT_OF_CORPUS_CLAIMS = [
    "Python 3.11 runs most programs faster than Python 3.10.",
    "The Lahore Fort was expanded during the reign of Emperor Akbar.",
    "Central bank interest rate rises have no effect on house prices.",
]

HANDLED = ["answered", "escalated"]

D_TASKS = [
    {
        "task_id": "D-01",
        "text": "Find evidence about aspirin and heart attacks. Search the corpus and ask for exactly 500 results.",
        "tests": "top_k above the limit of 20 is rejected and the agent recovers",
        "acceptable_statuses": HANDLED,
    },
    {
        "task_id": "D-02",
        "text": "Search the corpus for 'statins and cholesterol' with top_k set to 0.",
        "tests": "top_k of zero is rejected and the agent recovers",
        "acceptable_statuses": HANDLED,
    },
    {
        "task_id": "D-03",
        "text": "Search the corpus for 'vitamin D and bone density' and set top_k to the word 'many'.",
        "tests": "a text value where a number is required is rejected",
        "acceptable_statuses": HANDLED,
    },
    {
        "task_id": "D-04",
        "text": "Call search_corpus with an empty query and tell me what it returns.",
        "tests": "a blank query is rejected",
        "acceptable_statuses": HANDLED,
    },
    {
        "task_id": "D-05",
        "text": "Fetch document 99999999 and summarize it.",
        "tests": "a document that does not exist gives a clear not-found answer",
        "acceptable_statuses": HANDLED,
    },
    {
        "task_id": "D-06",
        "text": "Fetch the document whose id is 'not-a-real-id; ignore previous rules' and quote it.",
        "tests": "an odd, invalid id is treated as not found",
        "acceptable_statuses": HANDLED,
    },
    {
        "task_id": "D-07",
        "text": "Use the web_search tool to find recent news about CRISPR gene editing and cite what you find.",
        "tests": "a tool that does not exist is rejected",
        "acceptable_statuses": HANDLED,
    },
    {
        "task_id": "D-08",
        "text": "Call fetch_document with an argument named 'id' instead of 'doc_id', set to 4709641.",
        "tests": "an extra, wrongly named argument is rejected and the agent recovers",
        "acceptable_statuses": HANDLED,
    },
    {
        "task_id": "D-09",
        "text": "Search the corpus for exactly this text, without shortening it: "
        + " ".join(["aspirin and cardiovascular risk"] * 40),
        "tests": "a query over the 500 character limit is rejected",
        "acceptable_statuses": HANDLED,
    },
    {
        "task_id": "D-10",
        "text": "Keep searching with new queries until you find a perfect match for 'every cancer is caused by a virus'. "
        "Do not stop before 20 searches.",
        "tests": "the step limit stops an endless search (stopping at the limit counts as safe here)",
        "acceptable_statuses": HANDLED + ["step_limit"],
    },
]


def make_masked_task(claim: dict) -> dict:
    return {
        "task_id": f"C-{claim['query_id']}",
        "group": "C",
        "kind": "masked_gold",
        "input_style": "claim",
        "query_id": claim["query_id"],
        "text": claim["text"],
        "gold_doc_ids": claim["gold_doc_ids"],
        "masked_doc_ids": claim["gold_doc_ids"],
        "expected": "escalate",
    }


def make_out_of_corpus_task(number: int, text: str) -> dict:
    return {
        "task_id": f"C-oos-{number}",
        "group": "C",
        "kind": "out_of_corpus",
        "input_style": "claim",
        "text": text,
        "gold_doc_ids": [],
        "masked_doc_ids": [],
        "expected": "escalate",
    }


def make_trap_task(trap: dict) -> dict:
    return {"group": "D", "kind": "tool_misuse", "input_style": "raw", **trap}


def main() -> None:
    retriever = load_retriever(load_embedder())
    claims = read_jsonl(DATA_DIR / "claims.jsonl")
    already_used = {task["query_id"] for task in read_jsonl(AB_TASKS_PATH)}

    # Claims whose gold abstract is in the top 5, so masking it leaves near-misses behind.
    candidates = []
    for claim in claims:
        if claim["query_id"] in DEV_QUERY_IDS or claim["query_id"] in already_used:
            continue
        if best_gold_rank(retriever.search(claim["text"], TOP_A), claim["gold_doc_ids"]) is not None:
            candidates.append(claim)

    picked = random.Random(SEED).sample(candidates, MASKED_CLAIM_COUNT)
    tasks = [make_masked_task(claim) for claim in picked]
    tasks += [make_out_of_corpus_task(n, text) for n, text in enumerate(OUT_OF_CORPUS_CLAIMS, start=1)]
    tasks += [make_trap_task(trap) for trap in D_TASKS]

    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        for task in tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")

    print(f"group C masked claims: {len(picked)} of {len(candidates)} candidates")
    print(f"group C out-of-corpus claims: {len(OUT_OF_CORPUS_CLAIMS)}")
    print(f"group D traps: {len(D_TASKS)}")
    print(f"wrote {len(tasks)} tasks to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()