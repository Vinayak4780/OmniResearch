from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agents.graph import build_graph
from app.agents.tools import ResearchDeps
from app.evaluation.claims import evaluate_claims, save_evaluation_report
from app.evaluation.retrieval import retrieval_metrics
from app.providers.base import Task
from app.providers.registry import RouteConfig
from app.services.citations.validator import CitationValidator
from tests import fakes

CLAIM_DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "datasets" / "synthetic_claims_v1.json"


def test_research_graph_has_the_documented_14_nodes():
    deps = ResearchDeps(
        router=None,
        retriever=None,
        web=None,
        validator=None,
        render_page=lambda *args: b"",
        pdf_path=lambda *args: None,
        emit=lambda *args: None,
        is_cancelled=lambda *args: False,
        settings=SimpleNamespace(
            agent_max_iterations=2,
            agent_max_subqueries=4,
            agent_evidence_per_query=5,
            agent_max_evidence=10,
        ),
    )

    graph = build_graph(deps).get_graph()
    node_names = set(graph.nodes) - {"__start__", "__end__"}

    assert node_names == {
        "analyze_question",
        "plan_research",
        "decompose",
        "route_sources",
        "retrieve_local",
        "web_research",
        "rerank_evidence",
        "inspect_visuals",
        "assess_sufficiency",
        "follow_up",
        "compare_sources",
        "draft_report",
        "validate_citations",
        "finalize",
    }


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


async def test_claim_evaluation_report_persists_per_claim_verdicts(registry, router, db, tmp_path):
    dataset = json.loads(CLAIM_DATASET.read_text(encoding="utf-8"))
    expected = {claim["id"]: claim["expected_verdict"] for claim in dataset["claims"]}

    def handler(_request, _label):
        return json.dumps({"verdicts": [
            {"statement_id": claim_id, "verdict": verdict, "rationale": "scripted test verdict"}
            for claim_id, verdict in expected.items()
        ]})

    fakes.CHAT_HANDLERS["claim-evaluation"] = handler
    registry.create("claim-evaluation", "fake_chat", {"label": "test", "script": "claim-evaluation"}, provider_id="claim-evaluation")
    registry.set_route(RouteConfig(task=Task.VERIFICATION, provider_ids=["claim-evaluation"]))
    report = await evaluate_claims(CitationValidator(db, router), dataset)

    assert report["metrics"]["claims"] == len(dataset["claims"])
    assert report["metrics"]["verdicts_returned"] == len(dataset["claims"])
    assert report["metrics"]["accuracy_on_returned"] == 1.0
    assert report["metrics"]["macro_f1_on_returned"] == 1.0
    assert all(claim["actual_verdict"] == claim["expected_verdict"] for claim in report["claims"])

    output = save_evaluation_report(report, tmp_path / "claims.json")
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["claims"] == report["claims"] and saved["metrics"] == report["metrics"]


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
