"""Offline checks for the client and policy. Run: python selftest.py"""
from __future__ import annotations

from decision_client import MockDecisionClient, _build_result, build_decision_url
from samples import SAMPLE_TICKETS
from triage import QUESTIONS, evaluate


def check_parsing() -> None:
    payload = {
        "model": "gpt-6-luna",
        "answers": [
            {
                "type": "choice",
                "name": "team",
                "choice": "billing",
                "probabilities": [
                    {"value": "billing", "probability": 0.95},
                    {"value": "technical", "probability": 0.05},
                ],
                "confidence": 0.93,
            },
            {
                "type": "score",
                "name": "severity",
                "score": 1.1,
                "probabilities": [
                    {"value": 0, "label": "Cosmetic", "probability": 0.1},
                    {"value": 1, "label": "Workaround available", "probability": 0.7},
                    {"value": 2, "label": "Fully blocked", "probability": 0.2},
                ],
                "confidence": 0.55,
            },
            {"type": "predicate", "name": "refund_requested", "probability": 0.95},
            {"type": "refusal", "name": "contains_pii"},
        ],
        "usage": {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 0},
            "output_tokens": 0,
            "total_tokens": 1000,
        },
    }
    result = _build_result(payload, 100.0, 0.10, 0.01)
    assert result.answers["team"].choice == "billing"
    assert result.answers["team"].probabilities == {"billing": 0.95, "technical": 0.05}
    assert result.answers["severity"].score == 1.1
    assert result.answers["severity"].labels == [
        "Cosmetic",
        "Workaround available",
        "Fully blocked",
    ]
    assert result.answers["severity"].probabilities == [0.1, 0.7, 0.2]
    assert result.answers["refund_requested"].probability == 0.95
    assert result.answers["contains_pii"].type == "refusal"
    assert result.input_tokens == 1000 and result.cached_tokens == 400
    assert abs(result.estimated_cost_usd - 0.000064) < 1e-12


def check_urls() -> None:
    cases = {
        "https://r.openai.azure.com/": "https://r.openai.azure.com/openai/v1/decisions",
        "https://r.openai.azure.com/openai/v1/": "https://r.openai.azure.com/openai/v1/decisions",
        "https://r.openai.azure.com/openai/v1/decisions": "https://r.openai.azure.com/openai/v1/decisions",
        "https://r.services.ai.azure.com/": "https://r.services.ai.azure.com/openai/v1/decisions",
        "https://r.cognitiveservices.azure.com/": "https://r.cognitiveservices.azure.com/openai/v1/decisions",
    }
    for endpoint, expected in cases.items():
        assert build_decision_url(endpoint) == expected, endpoint


def check_policy() -> None:
    client = MockDecisionClient()
    for sample in SAMPLE_TICKETS:
        result = client.ask(sample["text"], QUESTIONS)
        assessment = evaluate(result, sample["text"])
        assert assessment["routing"]["team"] in {
            "billing",
            "technical",
            "account",
            "abuse",
        }
        assert assessment["priority"] in {"P1", "P2", "P3"}
        assert len(assessment["decisions"]) == len(QUESTIONS)
        assert assessment["actions"]
        for decision in assessment["decisions"]:
            assert 0.0 <= decision["confidence"] <= 1.0


def main() -> int:
    check_parsing()
    check_urls()
    check_policy()
    print("SELFTEST OK: parsing, URL normalization, and policy all pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
