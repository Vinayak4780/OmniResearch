"""Document-level retrieval metrics for offline benchmarks."""

from __future__ import annotations


def retrieval_metrics(
    rankings: list[list[str]], relevant_documents: list[set[str]], *, k: int = 5
) -> dict[str, float | int]:
    if k < 1:
        raise ValueError("k must be positive")
    if not rankings or len(rankings) != len(relevant_documents):
        raise ValueError("rankings and relevant_documents must have the same non-zero length")
    if any(not relevant for relevant in relevant_documents):
        raise ValueError("every query must have at least one relevant document")

    reciprocal_ranks: list[float] = []
    hits = 0
    for ranking, relevant in zip(rankings, relevant_documents):
        unique_ranking = list(dict.fromkeys(ranking))
        first_relevant = next(
            (rank for rank, document_id in enumerate(unique_ranking, start=1) if document_id in relevant),
            None,
        )
        reciprocal_ranks.append(1.0 / first_relevant if first_relevant else 0.0)
        if any(document_id in relevant for document_id in unique_ranking[:k]):
            hits += 1

    total = len(rankings)
    return {
        "queries": total,
        "mrr": sum(reciprocal_ranks) / total,
        f"hit_rate_at_{k}": hits / total,
    }
