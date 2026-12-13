from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from pretrain_eval.schema import BackendCapabilities, BackendConfig


@dataclass
class TokenLogprobResult:
    """Per-document log-likelihood result supporting tokenizer-agnostic BPB and position buckets."""

    total_logprob: float
    num_tokens: int
    num_bytes: int
    # Optional per-token (position_index, logprob, utf8_byte_len) for position-bucketed BPB
    token_records: list[tuple[int, float, int]] = field(default_factory=list)


class ModelBackend(ABC):
    """Unified interface across local HF, custom checkpoints, local servers, and remote APIs."""

    def __init__(self, config: BackendConfig) -> None:
        self.config = config

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Return what operations this backend supports."""

    @abstractmethod
    def score_text(
        self,
        text: str,
        *,
        max_seq_len: int | None = None,
        stride: int | None = None,
    ) -> TokenLogprobResult:
        """Compute total natural log-likelihood, token count, and UTF-8 byte count over a text."""

    @abstractmethod
    def loglikelihood(
        self,
        requests: list[tuple[str, str]],
    ) -> list[tuple[float, bool]]:
        """Score (context, continuation) pairs returning (sum_logprob, is_greedy) per pair."""

    @abstractmethod
    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> list[str]:
        """Generate continuations for raw base-model prompts."""

    def close(self) -> None:  # noqa: B027
        """Release resources (HTTP pools, GPU VRAM, etc.)."""
