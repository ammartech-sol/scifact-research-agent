"""Count how many SciFact claims fit exam groups A and B.

Group A: a gold abstract is in the top 5 of the hybrid search (claim text as the query).
Group B: no gold abstract in the top 5, but one in ranks 6 to 20.
Claims used while developing the agent prompt are left out (decision 61).
"""

from app.embedder import load_embedder
from app.retriever import REPO_ROOT, load_retriever, read_jsonl

DEV_QUERY_IDS = {"1", "3", "49", "50", "51", "53", "54"}
TOP_A = 5
TOP_B = 20


def best_gold_rank(ranked_ids: list[str], gold_ids: list[str]) -> int | None:
    """Rank (1 is best) of the best-placed gold abstract, or None if none is in the list."""
    gold = set(gold_ids)
    for position, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in gold:
            return position
    return None


def main() -> None:
    retriever = load_retriever(load_embedder())
    claims = read_jsonl(REPO_ROOT / "data" / "claims.jsonl")

    group_a, group_b, outside_top_20 = [], [], []
    for claim in claims:
        if claim["query_id"] in DEV_QUERY_IDS:
            continue
        ranked = retriever.search(claim["text"], TOP_B)
        rank = best_gold_rank(ranked, claim["gold_doc_ids"])
        if rank is None:
            outside_top_20.append(claim["query_id"])
        elif rank <= TOP_A:
            group_a.append(claim["query_id"])
        else:
            group_b.append(claim["query_id"])

    print(f"claims counted (dev claims left out): {len(group_a) + len(group_b) + len(outside_top_20)}")
    print(f"group A, gold in top {TOP_A}: {len(group_a)}")
    print(f"group B, gold in ranks {TOP_A + 1} to {TOP_B}: {len(group_b)}")
    print(f"gold outside the top {TOP_B}: {len(outside_top_20)}")


if __name__ == "__main__":
    main()