"""Two-tier LLM client with a cost tracker and an offline mock.

Pricing here is a **fiction for this exercise**: a flat charge per call,
regardless of token count. Fast tier $0.001/call, smart tier $0.01/call. Real
pricing is per token; we use a flat per-call price so that the only cost lever
is *how many calls you make and on which tier*, which is the thing being
evaluated.

Set ``USE_MOCK=true`` (or leave ``ANTHROPIC_API_KEY`` unset) to run offline. The
mock is deterministic and deliberately unintelligent — see ``MockBackend``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field

FAST = "fast"
SMART = "smart"

MODELS = {
    FAST: "claude-haiku-4-5-20251001",
    SMART: "claude-sonnet-5",
}

#: Tiers whose model no longer accepts the `temperature` parameter.
NO_TEMPERATURE_TIERS = frozenset({SMART})

PRICE_PER_CALL = {
    FAST: 0.001,
    SMART: 0.010,
}


class LLMError(RuntimeError):
    """Raised when a call fails after retries."""


@dataclass
class CostTracker:
    """Counts calls per tier and converts them to the fictional spend."""

    calls: dict[str, int] = field(default_factory=lambda: {FAST: 0, SMART: 0})
    failures: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, tier: str) -> None:
        with self._lock:
            self.calls[tier] += 1

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1

    @property
    def total_calls(self) -> int:
        return sum(self.calls.values())

    @property
    def spend(self) -> float:
        return sum(PRICE_PER_CALL[tier] * n for tier, n in self.calls.items())

    def summary(self) -> dict:
        return {
            "calls": dict(self.calls),
            "total_calls": self.total_calls,
            "spend_usd": round(self.spend, 4),
            "failures": self.failures,
        }


class MockBackend:
    """Deterministic offline stand-in for the API.

    It exists so the pipeline's plumbing runs without a key. It does not
    understand anything: it hashes the prompt for stable variation, echoes a
    little of the retrieved context, and — if the prompt asks for JSON — emits a
    fixed-shape object that always guesses ``answer``. Expect a score near the
    floor in mock mode; that is not a bug.
    """

    JSON_HINT = re.compile(r"\bjson\b", re.I)
    CONTEXT_HINT = re.compile(
        r"(?:^|\n)(?:#+ |)(?:context|docs?|snippet|source)[^\n]*\n(.+)", re.I | re.S
    )

    def __init__(self) -> None:
        self.latency = float(os.environ.get("MOCK_LATENCY_S", "0"))

    def complete(
        self, tier: str, system: str, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        if self.latency:
            time.sleep(self.latency)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        excerpt = self._excerpt(prompt)
        if self.JSON_HINT.search(prompt) or self.JSON_HINT.search(system):
            return json.dumps(
                {
                    "action": "answer",
                    "confidence": 0.5,
                    "answer": f"[mock:{digest}] {excerpt}",
                    "summary": f"[mock:{digest}] no real reasoning happened here",
                }
            )
        return (
            f"[mock:{digest}] This is mock output, not a real answer. "
            f"Nearest retrieved text: {excerpt}"
        )

    @staticmethod
    def _excerpt(prompt: str) -> str:
        match = MockBackend.CONTEXT_HINT.search(prompt)
        body = match.group(1) if match else prompt
        flat = " ".join(body.split())
        return flat[:220]


class AnthropicBackend:
    def __init__(self, api_key: str) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - environment problem
            raise LLMError(
                "the `anthropic` package is required for live calls; "
                "pip install -r requirements.txt, or set USE_MOCK=true"
            ) from exc
        self._client = anthropic.Anthropic(api_key=api_key)

    def complete(
        self, tier: str, system: str, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        kwargs = {
            "model": MODELS[tier],
            "max_tokens": max_tokens,
            "system": system or "You are a helpful assistant.",
            "messages": [{"role": "user", "content": prompt}],
        }
        # The smart-tier model rejects `temperature` with a 400
        # ("temperature is deprecated for this model"), so only send it where
        # it is still accepted. As shipped, every smart call failed 3 times.
        if tier not in NO_TEMPERATURE_TIERS:
            kwargs["temperature"] = temperature
        message = self._client.messages.create(**kwargs)
        return "".join(
            block.text for block in message.content if getattr(block, "type", "") == "text"
        )


class LLMClient:
    """Thread-safe two-tier client.

    ``client.fast(prompt)`` and ``client.smart(prompt)`` are the two levers you
    have. Every call is counted whether or not it succeeds in a useful way, so
    retries cost money exactly like they do in real life.
    """

    def __init__(
        self,
        use_mock: bool | None = None,
        max_retries: int = 3,
        cost: CostTracker | None = None,
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if use_mock is None:
            use_mock = os.environ.get("USE_MOCK", "").lower() in ("1", "true", "yes")
        self.mock = bool(use_mock or not api_key)
        self.backend = MockBackend() if self.mock else AnthropicBackend(api_key)
        self.max_retries = max_retries
        self.cost = cost or CostTracker()

    def complete(
        self,
        prompt: str,
        tier: str = FAST,
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        if tier not in MODELS:
            raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(MODELS)}")
        last: Exception | None = None
        for attempt in range(self.max_retries):
            self.cost.record(tier)
            try:
                return self.backend.complete(
                    tier, system, prompt, max_tokens, temperature
                )
            except Exception as exc:  # noqa: BLE001 - surfaced below
                last = exc
                self.cost.record_failure()
                if attempt == self.max_retries - 1:
                    break
                time.sleep(2**attempt)
        raise LLMError(f"{tier} call failed after {self.max_retries} attempts: {last}")

    def fast(self, prompt: str, **kw) -> str:
        return self.complete(prompt, tier=FAST, **kw)

    def smart(self, prompt: str, **kw) -> str:
        return self.complete(prompt, tier=SMART, **kw)

    def describe(self) -> str:
        if self.mock:
            return "mock backend (deterministic, offline, not intelligent)"
        return f"anthropic: fast={MODELS[FAST]} smart={MODELS[SMART]}"
