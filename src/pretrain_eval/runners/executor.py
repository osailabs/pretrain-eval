from __future__ import annotations

import gzip
import json
import subprocess
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pretrain_eval import __version__
from pretrain_eval.backends.registry import create_backend
from pretrain_eval.runners.lm_eval_adapter import run_lm_eval_tasks
from pretrain_eval.runners.native_bpb import run_native_bpb_task
from pretrain_eval.schema import (
    EvalConfigMeta,
    EvalResult,
    JobRequest,
    MetricValue,
    SuiteTaskSpec,
)
from pretrain_eval.store import RepoStore, slugify

EventCallback = Callable[[dict[str, Any]], None]


def _get_git_commit(root_dir: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root_dir),
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        commit = out.decode("utf-8").strip()
        return commit or None
    except Exception:
        return None


def _write_samples_gzip(cache_dir: Path, eval_id: str, samples: list[dict[str, Any]]) -> Path:
    samples_dir = cache_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    out = samples_dir / f"{eval_id}.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for row in samples:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def execute_eval_job(
    request: JobRequest,
    store: RepoStore,
    *,
    cache_dir: Path | None = None,
    event_cb: EventCallback | None = None,
) -> tuple[EvalResult, Path]:
    """Run an evaluation end-to-end and persist canonical results into the repo store."""
    t_start = time.perf_counter()

    def emit(event_type: str, **payload: Any) -> None:
        if event_cb is not None:
            event_cb({"type": event_type, **payload})

    # Resolve tasks from suite if explicit tasks were not provided
    tasks: list[SuiteTaskSpec] = list(request.tasks)
    suite_name = request.suite
    suite_default_limit: int | None = None
    if not tasks and suite_name:
        suite_cfg = store.get_suite(suite_name)
        if suite_cfg is None:
            raise ValueError(f"Unknown suite '{suite_name}'.")
        tasks = list(suite_cfg.tasks)
        suite_default_limit = suite_cfg.default_limit
    if not tasks:
        raise ValueError("No tasks or valid suite specified for evaluation.")

    eff_limit = request.limit if request.limit is not None else suite_default_limit
    native_tasks = [t for t in tasks if t.engine == "native_bpb"]
    lm_tasks = [t for t in tasks if t.engine == "lm_eval"]
    total_units = max(1, len(native_tasks) + (len(lm_tasks) if lm_tasks else 0))
    completed_units = 0

    emit(
        "log",
        message=(
            f"Starting eval for '{request.subject.name}' ({request.backend.type}: "
            f"{request.backend.model_ref}) — {len(native_tasks)} native + {len(lm_tasks)} lm-eval task(s)"
        ),
    )

    all_metrics: dict[str, dict[str, MetricValue]] = {}
    all_samples: list[dict[str, Any]] = []
    runner_versions: dict[str, str] = {"pretrain_eval": __version__}

    need_backend_obj = bool(native_tasks) or (bool(lm_tasks) and not request.use_lm_eval_native_driver)
    backend = (
        create_backend(request.backend, ephemeral_api_key=request.ephemeral_api_key)
        if need_backend_obj
        else None
    )

    try:
        if backend is not None:
            caps = backend.capabilities()
            if any(t.requires_prompt_logprobs for t in native_tasks) and not caps.supports_prompt_logprobs:
                raise RuntimeError(
                    f"Backend '{request.backend.type}' ({request.backend.base_url or request.backend.model_ref}) "
                    "does not support prompt logprobs required by native BPB tasks. "
                    f"Details: {caps.notes}"
                )

        # 1. Native BPB tasks
        for task in native_tasks:
            assert backend is not None
            emit(
                "progress",
                progress=round(completed_units / total_units, 4),
                current_task=task.name,
                detail="loading dataset",
            )
            emit("log", message=f"[native_bpb] Running task '{task.name}'...")

            base_units = completed_units

            def _native_progress(
                tname: str,
                done: int,
                total: int,
                detail: str,
                _base: int = base_units,
            ) -> None:
                frac = (_base + (done / max(1, total))) / total_units
                emit(
                    "progress",
                    progress=round(min(frac, 0.99), 4),
                    current_task=tname,
                    detail=f"{done}/{total} ({detail})",
                )

            task_metrics, task_samples = run_native_bpb_task(
                backend,
                task,
                root_dir=store.root_dir,
                limit=eff_limit,
                progress_cb=_native_progress,
            )
            all_metrics.update(task_metrics)
            all_samples.extend(task_samples)
            completed_units += 1
            bpb_val = task_metrics.get(task.name, {}).get("bpb")
            if bpb_val:
                emit("log", message=f"[native_bpb] Completed '{task.name}': BPB = {bpb_val.value:.4f}")

        # 2. lm-evaluation-harness tasks
        if lm_tasks:
            lm_names = [t.lm_eval_task or t.name for t in lm_tasks]
            emit(
                "progress",
                progress=round(completed_units / total_units, 4),
                current_task=",".join(lm_names),
                detail="starting lm-eval-harness",
            )
            emit("log", message=f"[lm_eval] Running tasks: {', '.join(lm_names)}")

            def _lm_progress(tname: str, done: int, total: int, detail: str) -> None:
                frac = (completed_units + len(lm_tasks) * (done / max(1, total))) / total_units
                emit(
                    "progress",
                    progress=round(min(frac, 0.99), 4),
                    current_task=tname,
                    detail=f"{done}/{total} ({detail})",
                )

            lm_metrics, lm_vers, lm_samples = run_lm_eval_tasks(
                backend,
                request.backend,
                lm_tasks,
                num_fewshot=request.num_fewshot,
                limit=eff_limit,
                batch_size=request.batch_size,
                seed=request.seed,
                use_native_driver=request.use_lm_eval_native_driver,
                progress_cb=_lm_progress,
            )
            all_metrics.update(lm_metrics)
            runner_versions.update(lm_vers)
            all_samples.extend(lm_samples)
            completed_units += len(lm_tasks)
            emit("log", message=f"[lm_eval] Completed {len(lm_metrics)} task metric groups.")
    finally:
        if backend is not None:
            backend.close()

    duration = round(time.perf_counter() - t_start, 2)
    created_at = datetime.now(UTC)
    short_id = uuid.uuid4().hex[:8]
    suite_slug = slugify(suite_name or "custom")
    eval_id = f"{created_at.strftime('%Y-%m-%dT%H-%M-%SZ')}_{suite_slug}_{short_id}"

    runner_label = (
        "composite"
        if (native_tasks and lm_tasks)
        else ("native_bpb" if native_tasks else "lm_eval")
    )

    # Ensure backend saved to repo NEVER holds any raw secret
    clean_backend = request.backend.model_copy(deep=True)
    result = EvalResult(
        eval_id=eval_id,
        created_at=created_at,
        subject=request.subject,
        backend=clean_backend,
        eval_config=EvalConfigMeta(
            suite=suite_name,
            runner=runner_label,
            runner_versions=runner_versions,
            tasks=[t.name for t in tasks],
            num_fewshot=request.num_fewshot,
            limit=eff_limit,
            batch_size=request.batch_size,
            seed=request.seed,
            duration_seconds=duration,
            git_commit=_get_git_commit(store.root_dir),
        ),
        metrics=all_metrics,
        tags=list(dict.fromkeys(request.tags)),
        notes=request.notes,
    )

    saved_path = store.save_result(result, fmt=request.output_format)
    emit("log", message=f"Saved result to {saved_path}")

    if request.save_samples and all_samples:
        cdir = cache_dir or (store.root_dir / ".eval_cache")
        _write_samples_gzip(cdir, eval_id, all_samples)

    emit(
        "completed",
        progress=1.0,
        eval_id=eval_id,
        result_path=str(saved_path),
        duration_seconds=duration,
    )
    return result, saved_path
