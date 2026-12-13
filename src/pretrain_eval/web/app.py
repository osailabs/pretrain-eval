from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pretrain_eval import __version__
from pretrain_eval.backends.registry import probe_backend
from pretrain_eval.jobs import JobManager
from pretrain_eval.runners.lm_eval_adapter import is_lm_eval_available
from pretrain_eval.schema import (
    JobRecord,
    JobRequest,
    JobStatus,
    ProbeRequest,
    ProbeResponse,
    SubjectMeta,
    SweepRequest,
)
from pretrain_eval.store import RepoStore

STATIC_DIR = Path(__file__).parent / "static"


class DiscoverCheckpointsBody(BaseModel):
    directory: str
    glob_pattern: str = "step_*"
    run_id: str | None = None
    suite: str | None = None
    tokens_per_step: int | None = None


def _torch_status() -> dict[str, Any]:
    try:
        import torch  # type: ignore[import-not-found]

        cuda_avail = torch.cuda.is_available()
        devices = (
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if cuda_avail
            else []
        )
        return {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": cuda_avail,
            "gpu_count": len(devices),
            "gpus": devices,
        }
    except ImportError:
        return {
            "installed": False,
            "version": None,
            "cuda_available": False,
            "gpu_count": 0,
            "gpus": [],
        }


def create_app(
    *,
    root_dir: Path | str | None = None,
    results_dir: Path | str | None = None,
    configs_dir: Path | str | None = None,
    cache_dir: Path | str | None = None,
    max_local_jobs: int = 1,
    max_remote_jobs: int = 4,
) -> FastAPI:
    resolved_root = Path(root_dir or Path.cwd()).resolve()
    store = RepoStore(
        root_dir=resolved_root,
        results_dir=results_dir,
        configs_dir=configs_dir,
    )
    jobs = JobManager(
        store=store,
        cache_dir=Path(cache_dir) if cache_dir else None,
        max_local_jobs=max_local_jobs,
        max_remote_jobs=max_remote_jobs,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        jobs.shutdown()

    app = FastAPI(
        title="pretrain-eval",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.jobs = jobs

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    # ------------------------------------------------------------------
    # Repository & Index APIs
    # ------------------------------------------------------------------
    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        lm_ok, lm_ver = is_lm_eval_available()
        all_jobs = jobs.list_jobs()
        active_jobs = sum(
            1 for j in all_jobs if j.status in (JobStatus.QUEUED, JobStatus.RUNNING)
        )
        return {
            "version": __version__,
            "store": store.summary_stats(),
            "runtime": {
                "torch": _torch_status(),
                "lm_eval": {"installed": lm_ok, "version": lm_ver},
            },
            "jobs": {
                "total": len(all_jobs),
                "active": active_jobs,
            },
        }

    @app.post("/api/refresh")
    async def api_refresh() -> dict[str, Any]:
        store.refresh(force=True)
        return store.summary_stats()

    @app.get("/api/metrics")
    async def api_metrics() -> list[dict[str, Any]]:
        return store.list_metrics_catalog()

    @app.get("/api/runs")
    async def api_runs() -> list[dict[str, Any]]:
        return store.get_runs()

    @app.get("/api/results")
    async def api_results(
        kind: Literal["pretrained", "checkpoint"] | None = None,
        run_id: str | None = None,
        family: str | None = None,
        suite: str | None = None,
        tag: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        items = store.list_evals(
            kind=kind,
            run_id=run_id,
            family=family,
            suite=suite,
            tag=tag,
            search=search,
        )
        out: list[dict[str, Any]] = []
        for item in items:
            r = item.result
            out.append(
                {
                    "eval_id": r.eval_id,
                    "created_at": r.created_at.isoformat(),
                    "subject": r.subject.model_dump(mode="json"),
                    "effective_flops": r.subject.effective_flops(),
                    "backend": r.backend.model_dump(mode="json"),
                    "eval_config": r.eval_config.model_dump(mode="json"),
                    "metrics": {
                        t: {m: mv.model_dump(mode="json") for m, mv in md.items()}
                        for t, md in r.metrics.items()
                    },
                    "tags": r.tags,
                    "notes": r.notes,
                    "source_path": item.source_path,
                    "source_format": item.source_format,
                }
            )
        return out

    @app.get("/api/results/{eval_id}")
    async def api_result_detail(eval_id: str) -> dict[str, Any]:
        item = store.get_eval(eval_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Eval '{eval_id}' not found")
        raw_info = store.read_raw_file(eval_id)
        return {
            "result": item.result.model_dump(mode="json"),
            "effective_flops": item.result.subject.effective_flops(),
            "source_path": item.source_path,
            "source_format": item.source_format,
            "raw_text": raw_info[0] if raw_info else "",
            "run_meta": item.run_meta.model_dump(mode="json") if item.run_meta else None,
        }

    @app.get("/api/curves")
    async def api_curves(
        metrics: str = Query(..., description="Comma-separated task::metric keys"),
        x_axis: Literal["step", "tokens_seen", "flops", "created_at"] = "step",
        run_ids: str | None = None,
        baseline_ids: str | None = None,
    ) -> dict[str, Any]:
        metric_keys = [m.strip() for m in metrics.split(",") if m.strip()]
        rids = [x.strip() for x in run_ids.split(",") if x.strip()] if run_ids else None
        bids = [x.strip() for x in baseline_ids.split(",") if x.strip()] if baseline_ids else None
        return store.get_curves(
            metric_keys=metric_keys,
            x_axis=x_axis,
            run_ids=rids,
            baseline_eval_ids=bids,
        )

    @app.get("/api/leaderboard")
    async def api_leaderboard(
        metrics: str | None = None,
        run_mode: Literal["best", "latest", "all"] = "best",
        pareto_x: Literal["num_params", "active_params", "tokens_seen", "flops"] = "num_params",
        sort_by: str | None = None,
    ) -> dict[str, Any]:
        metric_keys = (
            [m.strip() for m in metrics.split(",") if m.strip()] if metrics else None
        )
        return store.get_leaderboard(
            metric_keys=metric_keys,
            run_mode=run_mode,
            pareto_x=pareto_x,
            sort_by=sort_by,
        )

    @app.get("/api/diff")
    async def api_diff(a: str = Query(...), b: str = Query(...)) -> dict[str, Any]:
        try:
            return store.diff_results(a, b)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Suites, Presets, Probe & Checkpoint Discovery
    # ------------------------------------------------------------------
    @app.get("/api/suites")
    async def api_suites() -> list[dict[str, Any]]:
        return [s.model_dump(mode="json") for s in store.get_suites()]

    @app.get("/api/backends/presets")
    async def api_backend_presets() -> list[dict[str, Any]]:
        return [p.model_dump(mode="json") for p in store.get_backend_presets()]

    @app.post("/api/backends/probe", response_model=ProbeResponse)
    async def api_probe_backend(body: ProbeRequest) -> ProbeResponse:
        return await asyncio.to_thread(
            probe_backend,
            body.backend,
            body.ephemeral_api_key,
        )

    @app.post("/api/checkpoints/discover")
    async def api_discover_checkpoints(body: DiscoverCheckpointsBody) -> list[dict[str, Any]]:
        try:
            candidates = store.discover_checkpoints(
                directory=body.directory,
                glob_pattern=body.glob_pattern,
                run_id=body.run_id,
                suite=body.suite,
                tokens_per_step=body.tokens_per_step,
            )
            return [c.model_dump(mode="json") for c in candidates]
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Isolated Evaluation Jobs & Live SSE Stream
    # ------------------------------------------------------------------
    @app.get("/api/jobs")
    async def api_list_jobs() -> list[dict[str, Any]]:
        return [j.model_dump(mode="json") for j in jobs.list_jobs()]

    @app.post("/api/jobs")
    async def api_submit_job(body: JobRequest) -> dict[str, Any]:
        if not body.tasks and not body.suite:
            raise HTTPException(status_code=400, detail="Specify either 'suite' or 'tasks'.")
        if not body.tasks and body.suite and store.get_suite(body.suite) is None:
            raise HTTPException(status_code=400, detail=f"Unknown suite '{body.suite}'.")
        rec: JobRecord = jobs.submit(body)
        return rec.model_dump(mode="json")

    @app.post("/api/jobs/sweep")
    async def api_submit_sweep(body: SweepRequest) -> dict[str, Any]:
        try:
            candidates = store.discover_checkpoints(
                directory=body.directory,
                glob_pattern=body.glob_pattern,
                run_id=body.run_id,
                suite=body.suite,
                tokens_per_step=body.tokens_per_step,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        selected_set = set(body.selected_paths) if body.selected_paths else None
        submitted: list[dict[str, Any]] = []
        skipped: list[str] = []

        for cand in candidates:
            if selected_set is not None and cand.path not in selected_set:
                continue
            if body.skip_existing and cand.already_evaluated:
                skipped.append(cand.name)
                continue

            step_label = f"step-{cand.step}" if cand.step is not None else cand.name
            subj = SubjectMeta(
                kind="checkpoint",
                name=f"{body.run_id}@{step_label}",
                family=body.family,
                run_id=body.run_id,
                step=cand.step,
                tokens_seen=cand.tokens_seen,
                num_params=body.num_params,
                active_params=body.active_params,
                tokenizer_id=body.tokenizer_id,
                checkpoint_path=cand.path,
            )
            backend = body.backend_template.model_copy(update={"model_ref": cand.path})
            req = JobRequest(
                subject=subj,
                backend=backend,
                suite=body.suite,
                tasks=body.tasks,
                limit=body.limit,
                num_fewshot=body.num_fewshot,
                batch_size=body.batch_size,
                output_format=body.output_format,
                cuda_visible_devices=body.cuda_visible_devices,
                tags=body.tags,
                notes=body.notes,
                ephemeral_api_key=body.ephemeral_api_key,
            )
            rec = jobs.submit(req)
            submitted.append(rec.model_dump(mode="json"))

        return {"submitted": submitted, "skipped": skipped}

    @app.get("/api/jobs/{job_id}")
    async def api_get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return {
            "job": job.model_dump(mode="json"),
            "full_log": jobs.get_job_log(job_id),
        }

    @app.post("/api/jobs/{job_id}/cancel")
    async def api_cancel_job(job_id: str) -> dict[str, Any]:
        job = jobs.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return job.model_dump(mode="json")

    @app.get("/api/events")
    async def api_events(job_id: str = "*") -> StreamingResponse:
        loop = asyncio.get_running_loop()
        q = jobs.subscribe(loop, job_id=job_id)

        async def event_gen():
            try:
                yield f"data: {json.dumps({'type': 'connected', 'job_id': job_id})}\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                jobs.unsubscribe(q, job_id=job_id)

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app
