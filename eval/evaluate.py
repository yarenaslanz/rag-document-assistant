import json
from pathlib import Path

from rag.store import search

QUESTIONS_PATH = Path("eval/questions.jsonl")
KS = (1, 3, 5)


def load_questions(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def first_hit_rank(hits: list[dict], source: str, pages: list[int]) -> int | None:
    """Return the 1-based rank of the first correct chunk, or none."""
    for rank, hit in enumerate(hits, start=1):
        if hit["source"] == source and hit["page"] in pages:
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def main() -> None:
    questions = load_questions(QUESTIONS_PATH)
    ranks = []
    for q in questions:
        hits = search(q["question"], k=max(KS))
        rank = first_hit_rank(hits, q["source"], q["pages"])
        ranks.append(rank)
        print(f"{rank or 'MISS':>4}  {q['question']}")
        if rank != 1:
            print(f"      expected: {q['source']} {q['pages']}")
            print(f"      got:      {[(h['source'], h['page']) for h in hits]}")

    print(f"\nQuestions: {len(questions)}")
    for k in KS:
        print(f"Recall@{k}: {recall_at_k(ranks, k):.2f}")
    print(f"MRR@{max(KS)}: {mean_reciprocal_rank(ranks):.2f}")


if __name__ == "__main__":
    main()