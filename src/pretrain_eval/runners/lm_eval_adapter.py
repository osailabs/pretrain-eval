from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pretrain_eval.backends.base import ModelBackend
from pretrain_eval.schema import BackendConfig, MetricValue, SuiteTaskSpec
from pretrain_eval.store.importers import parse_lm_eval_metrics

ProgressCallback = Callable[[str, int, int, str], None]


def is_lm_eval_available() -> tuple[bool, str | None]:
    try:
        import lm_eval  # type: ignore[import-not-found]

        return True, getattr(lm_eval, "__version__", "installed")
    except ImportError:
        return False, None


def run_lm_eval_tasks(
    backend: ModelBackend | None,
    backend_config: BackendConfig,
    tasks: list[SuiteTaskSpec],
    *,
    num_fewshot: int | None = None,
    limit: int | None = None,
    batch_size: int | str | None = "auto",
    seed: int = 42,
    use_native_driver: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> tuple[dict[str, dict[str, MetricValue]], dict[str, str], list[dict[str, Any]]]:
    """Run one or more EleutherAI lm-evaluation-harness tasks programmatically."""
    try:
        import lm_eval  # type: ignore[import-not-found]
        from lm_eval.api.model import LM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "lm-evaluation-harness is not installed. Install with: uv sync --extra lm-eval"
        ) from exc

    lm_version = str(getattr(lm_eval, "__version__", "unknown"))
    task_names = [t.lm_eval_task or t.name for t in tasks]
    eff_limit = limit

    if use_native_driver:
        # Optional direct passthrough to lm_eval's native hf/local-completions drivers
        if backend_config.type == "hf_local":
            model_arg = f"pretrained={backend_config.model_ref}"
            if backend_config.dtype:
                model_arg += f",dtype={backend_config.dtype}"
            if progress_cb:
                progress_cb("lm_eval", 0, len(task_names), f"Running native hf driver on {task_names}")
            raw = lm_eval.simple_evaluate(
                model="hf",
                model_args=model_arg,
                tasks=task_names,
                num_fewshot=num_fewshot,
                limit=eff_limit,
                batch_size=batch_size or "auto",
                random_seed=seed,
                numpy_random_seed=seed,
                torch_random_seed=seed,
                log_samples=False,
            )
        elif backend_config.type == "openai_compat":
            base_url = (backend_config.base_url or "http://127.0.0.1:8001/v1").rstrip("/")
            model_arg = (
                f"model={backend_config.model_ref},"
                f"base_url={base_url}/completions,"
                f"num_concurrent={backend_config.max_concurrent}"
            )
            if progress_cb:
                progress_cb(
                    "lm_eval",
                    0,
                    len(task_names),
                    f"Running native local-completions on {task_names}",
                )
            raw = lm_eval.simple_evaluate(
                model="local-completions",
                model_args=model_arg,
                tasks=task_names,
                num_fewshot=num_fewshot,
                limit=eff_limit,
                batch_size=batch_size or 1,
                random_seed=seed,
                numpy_random_seed=seed,
                torch_random_seed=seed,
                log_samples=False,
            )
        else:
            raise ValueError(
                f"use_native_driver is not supported for backend type '{backend_config.type}'."
            )
    else:
        if backend is None:
            raise ValueError("ModelBackend instance required when use_native_driver=False.")

        class PretrainEvalLM(LM):
            """Thin lm-eval LM subclass routing all calls through pretrain-eval's ModelBackend."""

            def __init__(self, wrapped: ModelBackend) -> None:
                super().__init__()
                self._backend = wrapped

            def loglikelihood(self, requests: list[Any]) -> list[tuple[float, bool]]:
                pairs = [(req.args[0], req.args[1]) for req in requests]
                total = len(pairs)
                chunk = max(1, min(32, self._backend.config.max_concurrent * 2))
                out: list[tuple[float, bool]] = []
                for start in range(0, total, chunk):
                    part = pairs[start : start + chunk]
                    out.extend(self._backend.loglikelihood(part))
                    if progress_cb:
                        progress_cb(
                            ",".join(task_names),
                            min(start + len(part), total),
                            total,
                            "loglikelihood",
                        )
                return out

            def loglikelihood_rolling(self, requests: list[Any]) -> list[float]:
                total = len(requests)
                out: list[float] = []
                for idx, req in enumerate(requests, start=1):
                    text = req.args[0]
                    res = self._backend.score_text(text)
                    out.append(res.total_logprob)
                    if progress_cb:
                        progress_cb(",".join(task_names), idx, total, "loglikelihood_rolling")
                return out

            def generate_until(self, requests: list[Any]) -> list[str]:
                total = len(requests)
                out: list[str] = []
                for idx, req in enumerate(requests, start=1):
                    prompt = req.args[0]
                    gen_kwargs = req.args[1] if len(req.args) > 1 and isinstance(req.args[1], dict) else {}
                    until = gen_kwargs.get("until")
                    if isinstance(until, str):
                        until = [until]
                    max_gen = int(gen_kwargs.get("max_gen_toks", 256))
                    temp = float(gen_kwargs.get("temperature", 0.0))
                    gen = self._backend.generate(
                        [prompt],
                        max_new_tokens=max_gen,
                        stop=until,
                        temperature=temp,
                    )
                    out.append(gen[0] if gen else "")
                    if progress_cb:
                        progress_cb(",".join(task_names), idx, total, "generate_until")
                return out

        lm_model = PretrainEvalLM(backend)
        raw = lm_eval.simple_evaluate(
            model=lm_model,
            tasks=task_names,
            num_fewshot=num_fewshot,
            limit=eff_limit,
            batch_size=batch_size or 1,
            random_seed=seed,
            numpy_random_seed=seed,
            torch_random_seed=seed,
            log_samples=False,
        )

    if not isinstance(raw, dict) or "results" not in raw:
        raise RuntimeError("lm_eval.simple_evaluate returned unexpected output.")

    metrics = parse_lm_eval_metrics(raw["results"], raw.get("n-samples"))
    if progress_cb:
        progress_cb(",".join(task_names), len(task_names), len(task_names), "done")

    return metrics, {"lm_eval": lm_version}, []
