from __future__ import annotations

import pytest

from app.evaluation.retrieval import retrieval_metrics


def test_retrieval_metrics_use_first_relevant_document_rank():
    metrics = retrieval_metrics(
        [["noise", "target", "target"], ["target", "noise"]],
        [{"target"}, {"target"}],
        k=2,
    )

    assert metrics == {"queries": 2, "mrr": 0.75, "hit_rate_at_2": 1.0}


def test_retrieval_metrics_score_missing_relevant_documents_as_zero():
    assert retrieval_metrics([["noise"]], [{"target"}]) == {
        "queries": 1,
        "mrr": 0.0,
        "hit_rate_at_5": 0.0,
    }


@pytest.mark.parametrize(
    ("rankings", "relevant", "k"),
    [
        ([], [], 5),
        ([["a"]], [], 5),
        ([["a"]], [set()], 5),
        ([["a"]], [{"a"}], 0),
    ],
)
def test_retrieval_metrics_reject_invalid_inputs(rankings, relevant, k):
    with pytest.raises(ValueError):
        retrieval_metrics(rankings, relevant, k=k)
