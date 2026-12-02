from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from typing import Any

# Azure OpenAI Decisions API (gpt-6-luna).
# Docs: https://learn.microsoft.com/azure/foundry/openai/how-to/decisions
DECISION_PATH = "/openai/v1/decisions"
DEFAULT_PRICE_PER_MILLION_INPUT = 0.10
DEFAULT_PRICE_PER_MILLION_CACHED = 0.01
RETRY_STATUS = {429, 500, 502, 503, 504}
TOKEN_SCOPE = "https://cognitiveservices.azure.com/.default"


class DecisionAPIError(RuntimeError):
    def __init__(
        self,
        message: str,
        status: int | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


@dataclass
class Answer:
    name: str
    type: str
    choice: str | bool | None = None
    probabilities: dict[str, float] | list[float] | None = None
    score: float | None = None
    probability: float | None = None
    confidence: float | None = None
    labels: list[str] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def refused(self) -> bool:
        return self.type == "refusal"

    @property
    def top_probability(self) -> float:
        if self.type == "predicate":
            p = self.probability if self.probability is not None else 0.0
            return max(p, 1.0 - p)
        if self.type == "choice" and isinstance(self.probabilities, dict):
            if self.probabilities:
                return max(self.probabilities.values())
        if isinstance(self.probabilities, list) and self.probabilities:
            return max(self.probabilities)
        if self.confidence is not None:
            return self.confidence
        return 0.0


@dataclass
class DecisionResult:
    model: str
    answers: dict[str, Answer]
    usage: dict[str, Any]
    latency_ms: float
    raw: dict[str, Any]
    input_tokens: int
    cached_tokens: int
    estimated_cost_usd: float
    mock: bool = False

    def answer(self, name: str) -> Answer | None:
        return self.answers.get(name)


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_prob_map(value: Any) -> dict[str, float] | None:
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for key, item in value.items():
            if isinstance(item, dict):
                item = item.get("probability", item.get("prob", item.get("confidence")))
            number = _to_float(item)
            if number is not None:
                out[str(key)] = number
        return out or None
    if isinstance(value, list):
        out = {}
        for item in value:
            if not isinstance(item, dict):
                continue
            key = item.get("value")
            if key is None:
                for candidate in ("option", "label", "choice", "name"):
                    if item.get(candidate) is not None:
                        key = item.get(candidate)
                        break
            number = _to_float(
                item.get("probability", item.get("prob", item.get("confidence")))
            )
            if key is not None and number is not None:
                out[str(key)] = number
        return out or None
    return None


def _as_prob_list(value: Any) -> list[float] | None:
    if isinstance(value, dict):
        try:
            ordered = sorted(value.items(), key=lambda kv: int(kv[0]))
            numbers = [_to_float(v) for _, v in ordered]
        except (TypeError, ValueError):
            numbers = [_to_float(v) for v in value.values()]
        clean = [n for n in numbers if n is not None]
        return clean or None
    if isinstance(value, list):
        out: list[float] = []
        for item in value:
            if isinstance(item, dict):
                number = _to_float(item.get("probability", item.get("prob")))
                if number is not None:
                    out.append(number)
            else:
                number = _to_float(item)
                if number is not None:
                    out.append(number)
        return out or None
    return None


def _score_series(value: Any) -> tuple[list[float] | None, list[str] | None]:
    """Return (probabilities ordered by level index, level labels)."""
    if not isinstance(value, list):
        return _as_prob_list(value), None
    items: list[tuple[Any, str | None, float]] = []
    for item in value:
        if isinstance(item, dict):
            probability = _to_float(item.get("probability", item.get("prob")))
            level_value = item.get("value")
            label = item.get("label")
        else:
            probability = _to_float(item)
            level_value = None
            label = None
        if probability is not None:
            items.append((level_value, label, probability))
    if not items:
        return None, None

    def sort_key(entry: tuple[Any, str | None, float]) -> tuple[int, int]:
        try:
            return (0, int(entry[0]))
        except (TypeError, ValueError):
            return (1, 0)

    items.sort(key=sort_key)
    probabilities = [round(probability, 6) for _, _, probability in items]
    labels = [
        str(label) if label is not None else str(index)
        for index, (_, label, _) in enumerate(items)
    ]
    return probabilities, labels


def _normalize_answer(name: str, raw: Any) -> Answer:
    if not isinstance(raw, dict):
        raw = {"value": raw}

    kind = str(raw.get("type") or "").lower()
    if kind in ("boolean", "predicate", "bool", "noul"):
        kind = "predicate"
    if kind not in ("predicate", "choice", "score", "refusal"):
        if raw.get("choice") is not None:
            kind = "choice"
        elif raw.get("score") is not None:
            kind = "score"
        elif raw.get("probability") is not None or raw.get("noul") is not None:
            kind = "predicate"
        else:
            kind = "predicate"

    confidence = _to_float(raw.get("confidence"))

    if kind == "refusal":
        return Answer(name=name, type="refusal", raw=raw)

    if kind == "predicate":
        probability = _to_float(raw.get("probability"))
        if probability is None:
            probability = _to_float(raw.get("noul"))
        if probability is None:
            probability = _to_float(raw.get("p_true"))
        probabilities = _as_prob_map(raw.get("probabilities"))
        if probability is None and probabilities:
            for key in ("true", "yes", "True", "Yes"):
                if key in probabilities:
                    probability = probabilities[key]
                    break
        if probability is None and confidence is not None:
            probability = confidence
        return Answer(
            name=name,
            type="predicate",
            probability=probability,
            confidence=confidence if confidence is not None else probability,
            raw=raw,
        )

    if kind == "choice":
        choice = raw.get("choice")
        if isinstance(choice, dict):
            for candidate in ("value", "key", "label"):
                if choice.get(candidate) is not None:
                    choice = choice.get(candidate)
                    break
        probabilities = _as_prob_map(raw.get("probabilities"))
        if probabilities is None:
            probabilities = _as_prob_map(raw.get("choices"))
        if confidence is None and probabilities:
            confidence = max(probabilities.values())
        return Answer(
            name=name,
            type="choice",
            choice=choice,
            probabilities=probabilities,
            confidence=confidence,
            raw=raw,
        )

    score = raw.get("score")
    if isinstance(score, dict):
        score = score.get("value", score.get("score", score.get("level")))
    score = _to_float(score)
    probabilities, labels = _score_series(raw.get("probabilities"))
    if probabilities is None:
        probabilities, labels = _score_series(raw.get("levels"))
    if score is None and probabilities:
        score = sum(index * p for index, p in enumerate(probabilities))
    return Answer(
        name=name,
        type="score",
        score=score,
        probabilities=probabilities,
        labels=labels,
        confidence=confidence,
        raw=raw,
    )


def _normalize_answers(payload: dict[str, Any]) -> dict[str, Answer]:
    raw_answers = payload.get("answers")
    items: list[tuple[str, Any]] = []
    if isinstance(raw_answers, dict):
        items = [(str(k), v) for k, v in raw_answers.items()]
    elif isinstance(raw_answers, list):
        for index, item in enumerate(raw_answers):
            label = item.get("name") if isinstance(item, dict) else None
            name = str(label if label is not None else f"question_{index}")
            items.append((name, item))
    return {name: _normalize_answer(name, raw) for name, raw in items}


def _build_result(
    payload: dict[str, Any],
    latency_ms: float,
    price_per_million_input: float,
    price_per_million_cached: float,
    mock: bool = False,
) -> DecisionResult:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    input_tokens = 0
    for key in ("input_tokens", "prompt_tokens", "inputTokens", "promptTokens"):
        value = usage.get(key)
        if isinstance(value, (int, float)):
            input_tokens = int(value)
            break

    cached_tokens = 0
    details = usage.get("input_tokens_details")
    if isinstance(details, dict):
        value = details.get("cached_tokens")
        if isinstance(value, (int, float)):
            cached_tokens = int(value)
    if not cached_tokens:
        value = usage.get("cached_tokens")
        if isinstance(value, (int, float)):
            cached_tokens = int(value)
    cached_tokens = min(cached_tokens, input_tokens)

    uncached = max(input_tokens - cached_tokens, 0)
    cost = (
        uncached / 1_000_000 * price_per_million_input
        + cached_tokens / 1_000_000 * price_per_million_cached
    )

    return DecisionResult(
        model=str(payload.get("model") or ""),
        answers=_normalize_answers(payload),
        usage=usage,
        latency_ms=latency_ms,
        raw=payload,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        estimated_cost_usd=cost,
        mock=mock,
    )


def build_decision_url(endpoint: str) -> str:
    base = (endpoint or "").strip().rstrip("/")
    if not base:
        raise DecisionAPIError("A Foundry or Azure OpenAI endpoint is required.")
    lower = base.lower()
    if lower.endswith("/decisions"):
        return base
    if lower.endswith("/openai/v1"):
        return base + "/decisions"
    if lower.endswith("/openai"):
        return base + "/v1/decisions"
    return base + DECISION_PATH


class DecisionClient:
    def __init__(
        self,
        endpoint: str,
        deployment: str,
        api_key: str | None = None,
        entra_token: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        price_per_million_input: float = DEFAULT_PRICE_PER_MILLION_INPUT,
        price_per_million_cached: float = DEFAULT_PRICE_PER_MILLION_CACHED,
    ) -> None:
        self.url = build_decision_url(endpoint)
        self.endpoint = endpoint
        self.deployment = deployment
        self.api_key = api_key
        self.entra_token = entra_token
        self.timeout = timeout
        self.max_retries = max_retries
        self.price_per_million_input = price_per_million_input
        self.price_per_million_cached = price_per_million_cached
        self._credential = None
        if not self.api_key and not self.entra_token:
            self._credential = self._make_credential()

    @staticmethod
    def _make_credential():
        try:
            from azure.identity import DefaultAzureCredential
        except ImportError as exc:
            raise DecisionAPIError(
                "No credential found. Set AZURE_OPENAI_API_KEY, or set AZURE_ENTRA_TOKEN, "
                "or run 'pip install azure-identity' to sign in with Microsoft Entra ID."
            ) from exc
        return DefaultAzureCredential()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
            return headers
        token = self.entra_token
        if not token:
            token = self._credential.get_token(TOKEN_SCOPE).token
        headers["Authorization"] = f"Bearer {token}"
        return headers

    def _post(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        data = json.dumps(body).encode("utf-8")
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                self.url, data=data, headers=self._headers(), method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                latency_ms = (time.perf_counter() - started) * 1000
                try:
                    payload = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise DecisionAPIError("The Decisions API returned invalid JSON.") from exc
                if not isinstance(payload, dict):
                    raise DecisionAPIError("The Decisions API returned an unexpected payload.")
                return payload, latency_ms
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_error = exc
                if exc.code in RETRY_STATUS and attempt < self.max_retries:
                    time.sleep(min(8.0, 0.5 * 2**attempt) + random.random() * 0.2)
                    continue
                raise DecisionAPIError(
                    f"The Decisions API returned HTTP {exc.code} from {self.url}. {detail[:400]}",
                    status=exc.code,
                    body=detail,
                ) from exc
            except urllib.error.URLError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(8.0, 0.5 * 2**attempt) + random.random() * 0.2)
                    continue
                raise DecisionAPIError(
                    f"Could not reach the Decisions API at {self.url}: {exc.reason}"
                ) from exc
        raise DecisionAPIError(f"The Decisions API call failed: {last_error}")

    def ask(
        self,
        state: Any,
        questions: list[dict[str, Any]],
        model: str | None = None,
    ) -> DecisionResult:
        body: dict[str, Any] = {
            "model": model or self.deployment,
            "input": state,
            "questions": questions,
        }
        payload, latency_ms = self._post(body)
        return _build_result(
            payload,
            latency_ms,
            self.price_per_million_input,
            self.price_per_million_cached,
        )

    @classmethod
    def from_env(cls, **overrides: Any) -> "DecisionClient":
        endpoint = (
            os.environ.get("AZURE_OPENAI_ENDPOINT")
            or os.environ.get("AZURE_ENDPOINT")
            or os.environ.get("AZURE_AI_FOUNDRY_ENDPOINT")
            or os.environ.get("FOUNDRY_ENDPOINT")
        )
        if not endpoint:
            raise DecisionAPIError(
                "Set AZURE_OPENAI_ENDPOINT to your Azure OpenAI / Foundry resource endpoint, "
                "for example https://your-resource.openai.azure.com/"
            )
        deployment = (
            os.environ.get("DEPLOYMENT_NAME")
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
            or "gpt-6-luna"
        )
        options: dict[str, Any] = {
            "endpoint": endpoint,
            "deployment": deployment,
            "api_key": (
                os.environ.get("AZURE_OPENAI_API_KEY")
                or os.environ.get("AZURE_API_KEY")
                or os.environ.get("AZURE_AI_API_KEY")
            ),
            "entra_token": os.environ.get("AZURE_ENTRA_TOKEN"),
            "price_per_million_input": float(
                os.environ.get("LUNA_PRICE_PER_M_INPUT", DEFAULT_PRICE_PER_MILLION_INPUT)
            ),
            "price_per_million_cached": float(
                os.environ.get("LUNA_PRICE_PER_M_CACHED", DEFAULT_PRICE_PER_MILLION_CACHED)
            ),
        }
        options.update(overrides)
        return cls(**options)


class MockDecisionClient:
    def __init__(
        self,
        price_per_million_input: float = DEFAULT_PRICE_PER_MILLION_INPUT,
        price_per_million_cached: float = DEFAULT_PRICE_PER_MILLION_CACHED,
    ) -> None:
        self.deployment = "gpt-6-luna-mock"
        self.url = "(mock) " + DECISION_PATH
        self.price_per_million_input = price_per_million_input
        self.price_per_million_cached = price_per_million_cached

    def ask(
        self,
        state: Any,
        questions: list[dict[str, Any]],
        model: str | None = None,
    ) -> DecisionResult:
        text = state if isinstance(state, str) else json.dumps(state, sort_keys=True)
        seed = zlib.crc32(text.encode("utf-8"))
        low_confidence = seed % 5 == 0
        confidence = (
            0.42 + (seed % 10) / 100.0
            if low_confidence
            else 0.78 + (seed % 18) / 100.0
        )

        answers: list[dict[str, Any]] = []
        for question in questions:
            name = str(question.get("name") or f"question_{len(answers)}")
            kind = str(question.get("type", "")).lower()
            if kind == "choice":
                choices = question.get("choices") or []
                keys = [
                    str(choice.get("value")) if isinstance(choice, dict) else str(choice)
                    for choice in choices
                ]
                chosen = self._pick_choice(name, text, keys)
                answers.append(
                    {
                        "type": "choice",
                        "name": name,
                        "choice": chosen,
                        "confidence": round(confidence, 4),
                        "probabilities": [
                            {"value": key, "probability": probability}
                            for key, probability in self._distribution(
                                keys, chosen, confidence
                            ).items()
                        ],
                    }
                )
            elif kind == "score":
                levels = question.get("levels") or []
                labels = [
                    str(level.get("label")) if isinstance(level, dict) else str(level)
                    for level in levels
                ]
                index = self._severity(text, len(labels))
                distribution = self._level_distribution(len(labels), index, confidence)
                answers.append(
                    {
                        "type": "score",
                        "name": name,
                        "score": round(index, 4),
                        "confidence": round(confidence, 4),
                        "probabilities": [
                            {"value": position, "label": label, "probability": probability}
                            for position, (label, probability) in enumerate(
                                zip(labels, distribution)
                            )
                        ],
                    }
                )
            else:
                probability = self._flag_probability(name, text, seed)
                answers.append(
                    {
                        "type": "predicate",
                        "name": name,
                        "probability": round(probability, 4),
                    }
                )

        tokens = max(60, len(text) // 4 + 140)
        latency_ms = 90 + seed % 260
        payload = {
            "model": "gpt-6-luna-mock",
            "answers": answers,
            "usage": {
                "input_tokens": tokens,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens": 0,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": tokens,
            },
        }
        time.sleep(latency_ms / 1000)
        return _build_result(
            payload,
            latency_ms,
            self.price_per_million_input,
            self.price_per_million_cached,
            mock=True,
        )

    @staticmethod
    def _distribution(keys: list[str], chosen: str, confidence: float) -> dict[str, float]:
        if not keys:
            return {}
        chosen = chosen if chosen in keys else keys[0]
        others = [key for key in keys if key != chosen]
        result = {chosen: round(confidence, 4)}
        if others:
            share = (1.0 - confidence) / len(others)
            for key in others:
                result[key] = round(share, 4)
        return result

    @staticmethod
    def _level_distribution(count: int, index: float, confidence: float) -> list[float]:
        if count <= 0:
            return []
        level = max(0, min(count - 1, int(round(index))))
        values = [(1.0 - confidence) / max(1, count - 1) for _ in range(count)]
        values[level] = confidence
        return [round(value, 4) for value in values]

    @staticmethod
    def _pick_choice(name: str, text: str, keys: list[str]) -> str:
        lowered = text.lower()
        if name == "team" and keys:
            if "abuse" in keys and any(
                k in lowered
                for k in ("hacked", "breach", "home address", "threat", "abuse", "phishing", "stalking")
            ):
                return "abuse"
            if "billing" in keys and any(
                k in lowered
                for k in ("refund", "charged", "invoice", "receipt", "vat", "billing", "annual fee", "didn't upgrade")
            ):
                return "billing"
            if "account" in keys and any(
                k in lowered
                for k in ("sign in", "login", "password", "export", "csv", "how do i", "reset")
            ):
                return "account"
            if "technical" in keys:
                return "technical"
        return keys[0] if keys else ""

    @staticmethod
    def _severity(text: str, level_count: int) -> float:
        lowered = text.lower()
        if any(
            k in lowered
            for k in (
                "down",
                "outage",
                "critical",
                "urgent",
                "breach",
                "hacked",
                "home address",
                "deleted two weeks",
                "all eu customers",
                "every request",
            )
        ):
            index = 3
        elif any(
            k in lowered
            for k in (
                "crash",
                "sign in",
                "fails",
                "403",
                "cancel",
                "refund",
                "wrong vat",
                "didn't upgrade",
            )
        ):
            index = 2
        elif any(k in lowered for k in ("slow", "wrong", "settings", "warning", "bug", "issue")):
            index = 1
        else:
            index = 0
        return float(min(max(index, 0), max(level_count - 1, 0)))

    @staticmethod
    def _flag_probability(name: str, text: str, seed: int) -> float:
        lowered = text.lower()
        jitter = (seed % 12) / 100.0
        if name == "refund_requested":
            hit = any(k in lowered for k in ("refund", "charged twice", "money back", "return the extra"))
            return min(0.97, 0.9 + jitter) if hit else max(0.02, 0.06 + jitter / 2)
        if name == "contains_pii":
            hit = any(
                k in lowered
                for k in ("ssn", "social security", "card ending", "card number", "home address", "phone number", "passport")
            )
            return min(0.97, 0.88 + jitter) if hit else max(0.02, 0.07 + jitter / 2)
        if name == "churn_risk":
            hit = any(k in lowered for k in ("cancel", "competitor", "churn", "renewal", "lawsuit", "unacceptable"))
            return min(0.97, 0.85 + jitter) if hit else max(0.02, 0.08 + jitter / 2)
        return 0.5
