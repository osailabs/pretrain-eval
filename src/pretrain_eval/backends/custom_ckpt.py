from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any, Protocol

from pretrain_eval.backends.base import ModelBackend, TokenLogprobResult
from pretrain_eval.schema import BackendCapabilities, BackendConfig, ProbeResponse


class CustomModelAdapter(Protocol):
    """Contract returned by a user-supplied custom checkpoint loader hook.

    Implement `load_model(model_ref: str, config: BackendConfig) -> CustomModelAdapter`
    and pass `loader_hook="path/to/my_loader.py:load_model"` in BackendConfig.
    """

    tokenizer: Any
    max_seq_len: int

    def score_text(
        self, text: str, *, max_seq_len: int | None = None, stride: int | None = None
    ) -> TokenLogprobResult: ...

    def loglikelihood(self, requests: list[tuple[str, str]]) -> list[tuple[float, bool]]: ...

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> list[str]: ...


def _load_hook_callable(hook_spec: str) -> Any:
    if ":" not in hook_spec:
        raise ValueError(
            f"loader_hook must be '<module_or_file.py>:<function_name>', got '{hook_spec}'"
        )
    target, fn_name = hook_spec.rsplit(":", 1)
    target_path = Path(target).expanduser()
    if target_path.suffix == ".py" or target_path.exists():
        if not target_path.exists():
            raise FileNotFoundError(f"Loader hook file not found: {target_path}")
        spec = importlib.util.spec_from_file_location("pretrain_eval_custom_hook", target_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to import loader hook from {target_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)

    fn = getattr(module, fn_name, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"Hook callable '{fn_name}' not found in '{target}'")
    return fn


def probe_custom_ckpt(config: BackendConfig) -> ProbeResponse:
    if not config.loader_hook:
        return ProbeResponse(
            ok=False,
            capabilities=BackendCapabilities(),
            error=(
                "Custom checkpoint backend requires 'loader_hook' (e.g. 'loaders/my_model.py:load_model'). "
                "Custom checkpoint adapters are pluggable via pretrain_eval.backends.custom_ckpt.CustomModelAdapter."
            ),
        )
    try:
        _load_hook_callable(config.loader_hook)
    except Exception as exc:
        return ProbeResponse(
            ok=False,
            capabilities=BackendCapabilities(),
            error=f"Failed to resolve loader_hook '{config.loader_hook}': {exc}",
        )
    return ProbeResponse(
        ok=True,
        latency_ms=0.0,
        capabilities=BackendCapabilities(
            supports_generate=True,
            supports_prompt_logprobs=True,
            supports_loglikelihood_rolling=True,
            supports_local_tokenizer=True,
            available_models=[config.model_ref],
            notes=f"Custom loader hook '{config.loader_hook}' verified.",
        ),
    )


class CustomCheckpointBackend(ModelBackend):
    """Delegates evaluation to a user-provided custom pretraining checkpoint loader hook."""

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        if not config.loader_hook:
            raise NotImplementedError(
                "CustomCheckpointBackend requires backend.loader_hook "
                "(format: 'path/to/loader.py:load_model')."
            )
        loader_fn = _load_hook_callable(config.loader_hook)
        self._adapter: CustomModelAdapter = loader_fn(config.model_ref, config)

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            supports_generate=True,
            supports_prompt_logprobs=True,
            supports_loglikelihood_rolling=True,
            supports_local_tokenizer=True,
            available_models=[self.config.model_ref],
            notes=f"Custom checkpoint via {self.config.loader_hook}",
        )

    def score_text(
        self,
        text: str,
        *,
        max_seq_len: int | None = None,
        stride: int | None = None,
    ) -> TokenLogprobResult:
        return self._adapter.score_text(text, max_seq_len=max_seq_len, stride=stride)

    def loglikelihood(self, requests: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        return self._adapter.loglikelihood(requests)

    def generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> list[str]:
        return self._adapter.generate(
            prompts,
            max_new_tokens=max_new_tokens,
            stop=stop,
            temperature=temperature,
        )

    def close(self) -> None:
        close_fn = getattr(self._adapter, "close", None)
        if callable(close_fn):
            close_fn()
