"""Evaluation helpers for labeled claim-support datasets."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.services.citations.validator import CitationValidator
from app.services.research.evidence import Evidence


async def evaluate_claims(validator: CitationValidator, dataset: dict[str, Any]) -> dict[str, Any]:
    claims = dataset["claims"]
    valid_verdicts = {"supported", "partially_supported", "not_supported", "cannot_judge"}
    claim_ids = [claim["id"] for claim in claims]
    if not claims or len(set(claim_ids)) != len(claim_ids):
        raise ValueError("claim dataset must contain claims with unique ids")
    if any(claim.get("expected_verdict") not in valid_verdicts or not claim.get("context") for claim in claims):
        raise ValueError("each claim needs a valid expected_verdict and evidence context")
    evidence: dict[str, Evidence] = {}
    items = []
    for i, claim in enumerate(claims, start=1):
        evidence_id = f"E{i}"
        evidence[evidence_id] = Evidence(
            key=claim["id"],
            id=evidence_id,
            source_type="local",
            text=claim["context"],
            document_id="synthetic-evaluation",
            filename="synthetic-evaluation.pdf",
            page_no=1,
        )
        items.append({"id": claim["id"], "text": claim["claim"], "citations": [evidence_id]})

    verdicts, warnings = await validator.semantic(items, evidence)
    rows = []
    matched = 0
    confusion = {label: {prediction: 0 for prediction in sorted(valid_verdicts)} for label in sorted(valid_verdicts)}
    for claim in claims:
        verdict = verdicts.get(claim["id"])
        actual = verdict.verdict if verdict else None
        expected = claim["expected_verdict"]
        if actual is not None:
            matched += 1
            confusion[expected][actual] += 1
        rows.append({
            "id": claim["id"],
            "claim": claim["claim"],
            "context": claim["context"],
            "expected_verdict": expected,
            "actual_verdict": actual,
            "rationale": verdict.rationale if verdict else None,
            "correct": actual == expected if actual is not None else None,
        })

    per_class = {}
    for label in sorted(valid_verdicts):
        true_positive = confusion[label][label]
        predicted = sum(confusion[expected][label] for expected in valid_verdicts)
        support = sum(confusion[label].values())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "support": support,
        }
    return {
        "schema_version": 1,
        "evaluation": "synthetic_claim_verification",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {"name": dataset["name"], "version": dataset["version"]},
        "metrics": {
            "claims": len(claims),
            "verdicts_returned": matched,
            "coverage": matched / len(claims) if claims else 0.0,
            "accuracy_on_returned": sum(row["correct"] is True for row in rows) / matched if matched else None,
            "macro_f1_on_returned": sum(result["f1"] for result in per_class.values()) / len(per_class) if matched else None,
            "per_class": per_class,
            "confusion_matrix": confusion,
        },
        "limitations": [
            "Synthetic excerpts and labels evaluate agreement with these labels, not real-world truth.",
            "Semantic verdicts are model judgments and are not proof of faithfulness.",
        ],
        "warnings": warnings,
        "claims": rows,
    }


def save_evaluation_report(report: dict[str, Any], output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
