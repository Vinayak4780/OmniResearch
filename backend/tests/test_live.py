"""Optional live-provider tests. Skipped unless OMNI_LIVE_TESTS=1 and the relevant variables are set.

  OMNI_LIVE_TESTS=1 OMNI_LIVE_CHAT_BASE_URL=https://integrate.api.nvidia.com/v1 \
  OMNI_LIVE_CHAT_MODEL=meta/llama-3.3-70b-instruct OMNI_LIVE_CHAT_KEY=nvapi-... pytest -m live
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from app.core.netguard import OutboundPolicy
from app.evaluation.claims import evaluate_claims, save_evaluation_report
from app.providers.base import ChatMessage, ChatRequest, EmbeddingRequest, Task, WebSearchRequest
from app.providers.http import ProviderHttp
from app.providers.registry import RouteConfig
from app.services.citations.validator import CitationValidator

pytestmark = [pytest.mark.live, pytest.mark.skipif(os.environ.get("OMNI_LIVE_TESTS") != "1", reason="live tests disabled")]
CLAIM_DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "datasets" / "synthetic_claims_v1.json"


def need(*names: str) -> dict[str, str]:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        pytest.skip(f"missing {missing}")
    return {n: os.environ[n] for n in names}


@pytest.fixture
async def live_registry(db, secret_box):
    from app.providers.registry import ProviderRegistry

    http = ProviderHttp(OutboundPolicy())  # real DNS + SSRF checks
    yield ProviderRegistry(db, secret_box, http)
    await http.aclose()


async def test_live_openai_compatible_chat(live_registry):
    env = need("OMNI_LIVE_CHAT_BASE_URL", "OMNI_LIVE_CHAT_MODEL", "OMNI_LIVE_CHAT_KEY")
    rec = live_registry.create("live", "openai_compatible", {"base_url": env["OMNI_LIVE_CHAT_BASE_URL"], "chat_model": env["OMNI_LIVE_CHAT_MODEL"]}, {"api_key": env["OMNI_LIVE_CHAT_KEY"]})
    r = await live_registry.get(rec.id).chat(ChatRequest(messages=[ChatMessage(role="user", content="Reply with the single word: ready")], max_tokens=10))
    assert r.text.strip()


async def test_live_openai_compatible_embeddings(live_registry):
    env = need("OMNI_LIVE_EMBED_BASE_URL", "OMNI_LIVE_EMBED_MODEL", "OMNI_LIVE_EMBED_KEY")
    cfg = {"base_url": env["OMNI_LIVE_EMBED_BASE_URL"], "embedding_model": env["OMNI_LIVE_EMBED_MODEL"]}
    if os.environ.get("OMNI_LIVE_EMBED_INPUT_TYPE_FIELD"):
        cfg["embedding_input_type_field"] = os.environ["OMNI_LIVE_EMBED_INPUT_TYPE_FIELD"]
    rec = live_registry.create("live-emb", "openai_compatible", cfg, {"api_key": env["OMNI_LIVE_EMBED_KEY"]})
    r = await live_registry.get(rec.id).embed(EmbeddingRequest(texts=["kv cache paging", "weight quantization"]))
    assert len(r.vectors) == 2 and r.dims > 0


async def test_live_tavily(live_registry):
    env = need("OMNI_LIVE_TAVILY_KEY")
    rec = live_registry.create("tav", "tavily", {}, {"api_key": env["OMNI_LIVE_TAVILY_KEY"]})
    r = await live_registry.get(rec.id).search(WebSearchRequest(query="PagedAttention vLLM paper", max_results=3))
    assert r.results and all(x.url.startswith("http") for x in r.results)


async def test_live_builtin_extractor(live_registry):
    need("OMNI_LIVE_WEB")
    rec = live_registry.create("web", "builtin_web_extractor", {})
    h = await live_registry.get(rec.id).health_check()
    assert h.ok


async def test_live_labeled_claim_verification(registry, router, db):
    env = need("OMNI_LIVE_CHAT_BASE_URL", "OMNI_LIVE_CHAT_MODEL", "OMNI_LIVE_CHAT_KEY")
    rec = registry.create(
        "claim-evaluation-live",
        "openai_compatible",
        {"base_url": env["OMNI_LIVE_CHAT_BASE_URL"], "chat_model": env["OMNI_LIVE_CHAT_MODEL"]},
        {"api_key": env["OMNI_LIVE_CHAT_KEY"]},
        provider_id="claim-evaluation-live",
    )
    registry.set_route(RouteConfig(task=Task.VERIFICATION, provider_ids=[rec.id]))
    dataset_bytes = CLAIM_DATASET.read_bytes()
    dataset = json.loads(dataset_bytes)
    report = await evaluate_claims(CitationValidator(db, router), dataset)
    report["dataset"]["sha256"] = hashlib.sha256(dataset_bytes).hexdigest()
    report["provider"] = {"adapter": "openai_compatible", "model": env["OMNI_LIVE_CHAT_MODEL"]}
    report["results_scope"] = "Live model judgment against synthetic excerpt/label pairs"
    output = os.environ.get("OMNI_CLAIM_EVALUATION_OUTPUT") or str(
        Path(__file__).resolve().parents[1] / "evaluation" / "results" / "claim_verification_live.json"
    )
    path = save_evaluation_report(report, output)
    print(f"OMNI_LIVE_CLAIM_EVALUATION {path}: {json.dumps(report['metrics'], sort_keys=True)}")
    assert report["metrics"]["claims"] == len(dataset["claims"])
    assert report["metrics"]["verdicts_returned"] > 0, report["warnings"]
