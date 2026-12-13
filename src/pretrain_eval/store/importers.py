from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pretrain_eval.schema import (
    BackendConfig,
    EvalConfigMeta,
    EvalResult,
    MetricValue,
    SubjectMeta,
)

LOWER_IS_BETTER_TOKENS = (
    "bpb",
    "bits_per_byte",
    "perplexity",
    "ppl",
    "loss",
    "nll",
    "brier",
    "cer",
    "wer",
)


def is_higher_better(metric_name: str) -> bool:
    lower = metric_name.lower()
    return not any(tok in lower for tok in LOWER_IS_BETTER_TOKENS)


def parse_lm_eval_metrics(
    raw_results: dict[str, dict[str, Any]],
    n_samples: dict[str, Any] | None = None,
) -> dict[str, dict[str, MetricValue]]:
    """Convert lm-evaluation-harness results dict into canonical MetricValue mappings."""
    metrics: dict[str, dict[str, MetricValue]] = {}
    n_samples = n_samples or {}

    for task_name, task_dict in raw_results.items():
        if not isinstance(task_dict, dict):
            continue
        values: dict[str, float] = {}
        stderrs: dict[str, float] = {}

        for raw_key, raw_val in task_dict.items():
            if raw_key == "alias" or not isinstance(raw_val, (int, float)):
                continue
            if raw_val != raw_val:  # skip NaN
                continue
            # lm-eval v0.4 encodes metric keys as "<metric>,<filter>" e.g. "acc_norm,none"
            parts = raw_key.split(",", 1)
            base = parts[0]
            flt = parts[1] if len(parts) > 1 and parts[1] not in ("none", "") else ""
            if base.endswith("_stderr"):
                clean_base = base[: -len("_stderr")]
                final_key = f"{clean_base}[{flt}]" if flt else clean_base
                stderrs[final_key] = float(raw_val)
            else:
                final_key = f"{base}[{flt}]" if flt else base
                values[final_key] = float(raw_val)

        if not values:
            continue

        sample_info = n_samples.get(task_name)
        sample_count: int | None = None
        if isinstance(sample_info, dict):
            eff = sample_info.get("effective") or sample_info.get("original")
            if isinstance(eff, int):
                sample_count = eff

        task_metrics: dict[str, MetricValue] = {}
        for m_name, val in sorted(values.items()):
            task_metrics[m_name] = MetricValue(
                value=round(val, 6),
                stderr=round(stderrs[m_name], 6) if m_name in stderrs else None,
                samples=sample_count,
                higher_is_better=is_higher_better(m_name),
            )
        metrics[task_name] = task_metrics

    return metrics


def import_lm_eval_json(
    path: Path | str,
    *,
    subject: SubjectMeta,
    suite: str | None = None,
    tags: list[str] | None = None,
    notes: str = "",
) -> EvalResult:
    """Import an EleutherAI lm-evaluation-harness results JSON file into EvalResult."""
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    raw_results = data.get("results")
    if not isinstance(raw_results, dict):
        raise ValueError(f"Expected 'results' dict in lm-eval JSON file: {src}")

    metrics = parse_lm_eval_metrics(raw_results, data.get("n-samples"))
    cfg = data.get("config") or {}
    model_type = str(cfg.get("model") or "hf")
    model_args = str(cfg.get("model_args") or subject.name)

    backend_type = "openai_compat" if "openai" in model_type or "local-completions" in model_type else "hf_local"
    backend = BackendConfig(
        type=backend_type,
        model_ref=model_args,
        dtype=str(cfg.get("model_dtype")) if cfg.get("model_dtype") else None,
        device=str(cfg.get("device")) if cfg.get("device") else None,
    )

    duration: float | None = None
    raw_dur = data.get("total_evaluation_time_seconds")
    if raw_dur is not None:
        try:
            duration = float(raw_dur)
        except (TypeError, ValueError):
            duration = None

    ts = datetime.now(UTC)
    if isinstance(data.get("date"), (int, float)):
        ts = datetime.fromtimestamp(float(data["date"]), tz=UTC)

    short_id = uuid.uuid4().hex[:8]
    suite_name = suite or "lm_eval_import"
    eval_id = f"{ts.strftime('%Y-%m-%dT%H-%M-%SZ')}_{suite_name}_{short_id}"

    lm_ver = str(data.get("lm_eval_version") or "unknown")
    eval_config = EvalConfigMeta(
        suite=suite_name,
        runner="lm_eval",
        runner_versions={"lm_eval": lm_ver},
        tasks=sorted(metrics.keys()),
        limit=cfg.get("limit") if isinstance(cfg.get("limit"), int) else None,
        batch_size=cfg.get("batch_size"),
        duration_seconds=duration,
        git_commit=data.get("git_hash"),
    )

    return EvalResult(
        eval_id=eval_id,
        created_at=ts,
        subject=subject,
        backend=backend,
        eval_config=eval_config,
        metrics=metrics,
        tags=tags or ["imported", "lm-eval"],
        notes=notes or f"Imported from {src.name}",
    )
