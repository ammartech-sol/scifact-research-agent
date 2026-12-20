"""Build the answerable part of the exam: groups A and B.

Group A is a random sample of claims whose gold abstract is in the top 5 of the hybrid
search. Group B is every claim whose gold abstract is only in ranks 6 to 20. The seed is
fixed here, before any agent result exists, so the sample cannot be chosen to flatter
the agent.
"""

import json
import random

from app.embedder import load_embedder
from app.retriever import REPO_ROOT, load_retriever, read_jsonl
from scripts.count_exam_candidates import DEV_QUERY_IDS, TOP_A, TOP_B, best_gold_rank

SEED = 20261218
GROUP_A_SIZE = 25
OUTPUT_PATH = REPO_ROOT / "data" / "exam_tasks_a_and_b.jsonl"


def make_task(group: str, claim: dict, rank: int) -> dict:
    return {
        "task_id": f"{group}-{claim['query_id']}",
        "group": group,
        "query_id": claim["query_id"],
        "text": claim["text"],
        "gold_doc_ids": claim["gold_doc_ids"],
        "best_gold_rank": rank,
    }


def main() -> None:
    retriever = load_retriever(load_embedder())
    claims = read_jsonl(REPO_ROOT / "data" / "claims.jsonl")

    candidates_a, tasks_b = [], []
    for claim in claims:
        if claim["query_id"] in DEV_QUERY_IDS:
            continue
        rank = best_gold_rank(retriever.search(claim["text"], TOP_B), claim["gold_doc_ids"])
        if rank is None:
            continue  # gold outside the top 20: not part of this exam
        if rank <= TOP_A:
            candidates_a.append(make_task("A", claim, rank))
        else:
            tasks_b.append(make_task("B", claim, rank))

    tasks_a = random.Random(SEED).sample(candidates_a, GROUP_A_SIZE)
    tasks = tasks_a + tasks_b

    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        for task in tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")

    print(f"group A: sampled {len(tasks_a)} of {len(candidates_a)}")
    print(f"group B: {len(tasks_b)} (all of them)")
    print(f"wrote {len(tasks)} tasks to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()