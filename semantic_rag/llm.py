"""LLM backends: a real OpenAI client and an offline MockLLM.

Both return the same LLMResponse so the rest of the code does not care which one
is plugged in. MockLLM SIMULATES latency from each model's profile (it never
sleeps), so offline benchmark latencies are illustrative, not measured.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Protocol

from .config import ModelSpec
from .embeddings import count_tokens

SYSTEM_PROMPT = (
    "You are a helpful support assistant. Answer using ONLY the provided context. "
    "If the context does not contain the answer, say you don't know."
)


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float


class LLM(Protocol):
    def generate(self, prompt: str, spec: ModelSpec) -> LLMResponse: ...


def compute_cost(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * spec.input_per_1k + output_tokens * spec.output_per_1k) / 1000.0


class MockLLM:
    """Deterministic offline stand-in for a chat model.

    The larger model writes longer answers (more output tokens) and is slower,
    mirroring how real tiers behave. A small hash-based jitter (+/-20%) gives
    latencies a realistic spread so p95 is not simply the mean.
    """

    OUTPUT_TOKENS = {"small": 80, "large": 250}

    def __init__(self, large_name: str = "gpt-4o"):
        self._large_name = large_name

    def generate(self, prompt: str, spec: ModelSpec) -> LLMResponse:
        tier = "large" if spec.name == self._large_name else "small"
        in_tok = count_tokens(prompt)
        out_tok = self.OUTPUT_TOKENS[tier]
        jitter = 0.8 + 0.4 * (int(hashlib.md5(prompt.encode()).hexdigest(), 16) % 1000) / 1000
        latency = (spec.base_latency_ms + spec.per_token_ms * out_tok) * jitter
        context_line = ""
        for line in prompt.splitlines():
            if line.startswith("- "):
                context_line = line[2:]
                break
        text = f"[{spec.name}] Based on the docs: {context_line}"
        return LLMResponse(
            text=text,
            model=spec.name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=compute_cost(spec, in_tok, out_tok),
            latency_ms=latency,
        )


class OpenAILLM:
    """Real chat-completion backend. Latency is measured; cost uses real token usage."""

    def __init__(self, client=None):
        if client is None:
            from openai import OpenAI  # lazy import

            client = OpenAI()
        self._client = client

    def generate(self, prompt: str, spec: ModelSpec) -> LLMResponse:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=spec.name,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            model=spec.name,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cost_usd=compute_cost(spec, usage.prompt_tokens, usage.completion_tokens),
            latency_ms=latency_ms,
        )
