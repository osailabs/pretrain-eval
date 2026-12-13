from __future__ import annotations

import hashlib
import math
import time

from pretrain_eval.backends.base import ModelBackend, TokenLogprobResult
from pretrain_eval.schema import BackendCapabilities, BackendConfig, ProbeResponse


def probe_mock(config: BackendConfig) -> ProbeResponse:
    return ProbeResponse(
        ok=True,
        latency_ms=1.0,
        capabilities=BackendCapabilities(
            supports_generate=True,
            supports_prompt_logprobs=True,
            supports_loglikelihood_rolling=True,
            supports_local_tokenizer=True,
            available_models=[config.model_ref or "mock-base-1b"],
            notes="Deterministic mock backend for smoke testing and CI.",
        ),
    )


class MockBackend(ModelBackend):
    """Deterministic zero-dependency backend for smoke testing the eval pipeline."""

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        # Derive a deterministic quality factor from model_ref so different steps give smooth curves
        digest = hashlib.sha256(config.model_ref.encode("utf-8")).hexdigest()
        seed_frac = int(digest[:6], 16) / float(0xFFFFFF)
        # Base NLL per byte around 0.55 - 0.85 nats/byte (~0.80 - 1.22 BPB)
        self._base_bpb = float(config.extra.get("mock_bpb", 0.72 + seed_frac * 0.28))
        self._delay_s = float(config.extra.get("mock_delay_s", 0.0))

    def capabilities(self) -> BackendCapabilities:
        return probe_mock(self.config).capabilities

    def score_text(
        self,
        text: str,
        *,
        max_seq_len: int | None = None,
        stride: int | None = None,
    ) -> TokenLogprobResult:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        words = text.split()
        if not words:
            return TokenLogprobResult(total_logprob=0.0, num_tokens=0, num_bytes=0)

        total_lp = 0.0
        total_bytes = 0
        token_records: list[tuple[int, float, int]] = []
        ln2 = math.log(2.0)

        for pos, w in enumerate(words):
            seg = (w + " ") if pos + 1 < len(words) else w
            b_len = len(seg.encode("utf-8"))
            # Deterministic small variation + mild position improvement as context grows
            h = hashlib.md5(f"{self.config.model_ref}:{w}:{pos}".encode()).digest()
            jitter = ((h[0] / 255.0) - 0.5) * 0.16
            pos_bonus = -0.05 * min(1.0, pos / 200.0)
            tok_bpb = max(0.25, self._base_bpb + jitter + pos_bonus)
            lp = -(tok_bpb * ln2 * b_len)
            total_lp += lp
            total_bytes += b_len
            token_records.append((pos, lp, b_len))

        return TokenLogprobResult(
            total_logprob=total_lp,
            num_tokens=len(words),
            num_bytes=total_bytes,
            token_records=token_records,
        )

    def loglikelihood(self, requests: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        out: list[tuple[float, bool]] = []
        for ctx, cont in requests:
            res = self.score_text(cont)
            h = hashlib.md5(f"{self.config.model_ref}:{ctx}:{cont}".encode()).digest()
            is_greedy = (h[0] % 3) == 0
            out.append((res.total_logprob, is_greedy))
        return out

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> list[str]:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        return [f" [mock:{self.config.model_ref}]" for _ in prompts]
