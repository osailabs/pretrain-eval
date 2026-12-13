from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pretrain_eval.schema import JobRecord, JobRequest, JobStatus
from pretrain_eval.store import RepoStore
from pretrain_eval.worker import EVENT_PREFIX

MAX_LOG_TAIL = 250


def _utc_now() -> datetime:
    return datetime.now(UTC)


class JobManager:
    """Manages isolated subprocess eval jobs, GPU/API concurrency slots, logs, and SSE pub/sub."""

    def __init__(
        self,
        store: RepoStore,
        cache_dir: Path | None = None,
        *,
        max_local_jobs: int = 1,
        max_remote_jobs: int = 4,
    ) -> None:
        self.store = store
        self.cache_dir = (cache_dir or (store.root_dir / ".eval_cache")).resolve()
        self.jobs_dir = self.cache_dir / "jobs"
        self.logs_dir = self.cache_dir / "logs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._canceled_ids: set[str] = set()
        self._local_sem = threading.Semaphore(max(1, max_local_jobs))
        self._remote_sem = threading.Semaphore(max(1, max_remote_jobs))

        # Subscribers: list of (loop, asyncio.Queue) for job_id or "*" (all jobs)
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}

    # ------------------------------------------------------------------
    # Event pub/sub for SSE
    # ------------------------------------------------------------------
    def subscribe(
        self,
        loop: asyncio.AbstractEventLoop,
        job_id: str = "*",
    ) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]], job_id: str = "*") -> None:
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [(lp, sub_q) for lp, sub_q in subs if sub_q is not q]

    def _publish(self, job_id: str, event: dict[str, Any]) -> None:
        payload = {"job_id": job_id, **event}
        with self._lock:
            targets = list(self._subscribers.get(job_id, [])) + list(self._subscribers.get("*", []))
        for loop, q in targets:
            if loop.is_closed():
                continue

            def _put(queue: asyncio.Queue[dict[str, Any]] = q, item: dict[str, Any] = payload) -> None:
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(item)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                continue

    # ------------------------------------------------------------------
    # Job submission & control
    # ------------------------------------------------------------------
    def submit(self, request: JobRequest) -> JobRecord:
        job_id = f"job_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        task_names = [t.name for t in request.tasks]
        if not task_names and request.suite:
            suite = self.store.get_suite(request.suite)
            if suite:
                task_names = [t.name for t in suite.tasks]

        record = JobRecord(
            job_id=job_id,
            status=JobStatus.QUEUED,
            subject=request.subject.model_copy(deep=True),
            backend=request.backend.model_copy(deep=True),
            suite=request.suite,
            task_names=task_names,
            output_format=request.output_format,
            cuda_visible_devices=request.cuda_visible_devices,
            current_detail="Queued",
        )

        # Strip ephemeral secret before writing spec to disk
        ephemeral_key = request.ephemeral_api_key
        sanitized_req = request.model_copy(update={"ephemeral_api_key": None})
        spec_path = self.jobs_dir / f"{job_id}.spec.json"
        spec_payload = {
            "root_dir": str(self.store.root_dir),
            "results_dir": str(self.store.results_dir),
            "configs_dir": str(self.store.configs_dir),
            "cache_dir": str(self.cache_dir),
            "request": sanitized_req.model_dump(mode="json"),
        }
        spec_path.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

        with self._lock:
            self._jobs[job_id] = record

        self._publish(job_id, {"type": "job_update", "job": record.model_dump(mode="json")})

        is_local_heavy = request.backend.type in ("hf_local", "custom_ckpt")
        thread = threading.Thread(
            target=self._run_worker,
            args=(job_id, spec_path, is_local_heavy, request.cuda_visible_devices, ephemeral_key),
            name=f"eval-worker-{job_id}",
            daemon=True,
        )
        thread.start()
        return record

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            jobs = [j.model_copy(deep=True) for j in self._jobs.values()]
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def get_job_log(self, job_id: str) -> str:
        log_path = self.logs_dir / f"{job_id}.log"
        if log_path.exists():
            return log_path.read_text(encoding="utf-8", errors="replace")
        job = self.get_job(job_id)
        return "\n".join(job.log_tail) if job else ""

    def cancel_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELED):
                return job.model_copy(deep=True)
            self._canceled_ids.add(job_id)
            proc = self._procs.get(job_id)
            if job.status == JobStatus.QUEUED:
                job.status = JobStatus.CANCELED
                job.finished_at = _utc_now()
                job.current_detail = "Canceled before start"
                snapshot = job.model_copy(deep=True)
                self._publish(job_id, {"type": "job_update", "job": snapshot.model_dump(mode="json")})
                return snapshot

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            except OSError:
                pass
        return self.get_job(job_id)

    def shutdown(self) -> None:
        with self._lock:
            procs = list(self._procs.values())
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # Subprocess execution thread
    # ------------------------------------------------------------------
    def _append_log(self, job_id: str, log_file: Any, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        log_file.write(clean + "\n")
        log_file.flush()
        with self._lock:
            job = self._jobs[job_id]
            job.log_tail.append(clean)
            if len(job.log_tail) > MAX_LOG_TAIL:
                del job.log_tail[:-MAX_LOG_TAIL]
        self._publish(job_id, {"type": "log", "line": clean})

    def _run_worker(
        self,
        job_id: str,
        spec_path: Path,
        is_local_heavy: bool,
        cuda_visible_devices: str | None,
        ephemeral_api_key: str | None,
    ) -> None:
        sem = self._local_sem if is_local_heavy else self._remote_sem
        sem.acquire()
        try:
            with self._lock:
                if job_id in self._canceled_ids:
                    return
                job = self._jobs[job_id]
                job.status = JobStatus.RUNNING
                job.started_at = _utc_now()
                job.current_detail = "Starting worker subprocess..."
                self._publish(job_id, {"type": "job_update", "job": job.model_dump(mode="json")})

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            if cuda_visible_devices is not None and cuda_visible_devices.strip() != "":
                env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices.strip()
            if ephemeral_api_key:
                env["PRETRAIN_EVAL_API_KEY"] = ephemeral_api_key

            cmd = [sys.executable, "-m", "pretrain_eval.worker", "--spec", str(spec_path)]
            log_path = self.logs_dir / f"{job_id}.log"

            with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    cwd=str(self.store.root_dir),
                )
                with self._lock:
                    self._procs[job_id] = proc

                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    if raw_line.startswith(EVENT_PREFIX):
                        try:
                            ev = json.loads(raw_line[len(EVENT_PREFIX) :].strip())
                            self._handle_worker_event(job_id, ev, log_file)
                        except json.JSONDecodeError:
                            self._append_log(job_id, log_file, raw_line)
                    else:
                        self._append_log(job_id, log_file, raw_line)

                rc = proc.wait()

            with self._lock:
                self._procs.pop(job_id, None)
                job = self._jobs[job_id]
                job.finished_at = _utc_now()
                if job_id in self._canceled_ids:
                    job.status = JobStatus.CANCELED
                    job.current_detail = "Canceled"
                elif rc == 0 and job.status != JobStatus.FAILED:
                    job.status = JobStatus.COMPLETED
                    job.progress = 1.0
                    if not job.current_detail or job.current_detail == "Starting worker subprocess...":
                        job.current_detail = "Completed"
                else:
                    job.status = JobStatus.FAILED
                    if not job.error:
                        job.error = f"Worker exited with code {rc}"
                    job.current_detail = job.error
                snapshot = job.model_copy(deep=True)

            if snapshot.status == JobStatus.COMPLETED:
                self.store.refresh(force=True)
            self._publish(job_id, {"type": "job_update", "job": snapshot.model_dump(mode="json")})
        except Exception as exc:
            with self._lock:
                self._procs.pop(job_id, None)
                job = self._jobs[job_id]
                job.status = JobStatus.FAILED
                job.finished_at = _utc_now()
                job.error = f"{exc.__class__.__name__}: {exc}"
                job.current_detail = job.error
                snapshot = job.model_copy(deep=True)
            self._publish(job_id, {"type": "job_update", "job": snapshot.model_dump(mode="json")})
        finally:
            sem.release()

    def _handle_worker_event(self, job_id: str, ev: dict[str, Any], log_file: Any) -> None:
        etype = ev.get("type")
        if etype == "log":
            msg = str(ev.get("message", ""))
            for subline in msg.splitlines():
                self._append_log(job_id, log_file, subline)
            return

        with self._lock:
            job = self._jobs[job_id]
            if etype == "progress":
                if "progress" in ev:
                    job.progress = float(ev["progress"])
                if "current_task" in ev:
                    job.current_task = ev["current_task"]
                if "detail" in ev:
                    job.current_detail = str(ev["detail"])
            elif etype == "completed":
                job.progress = 1.0
                job.result_eval_id = ev.get("eval_id")
                job.result_path = ev.get("result_path")
                dur = ev.get("duration_seconds")
                job.current_detail = f"Done in {dur}s" if dur is not None else "Completed"
            elif etype == "error":
                job.error = str(ev.get("error", "Unknown error"))
                job.current_detail = job.error
            snapshot = job.model_copy(deep=True)

        self._publish(job_id, {"type": "job_update", "job": snapshot.model_dump(mode="json")})
