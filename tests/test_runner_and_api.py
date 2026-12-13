from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pretrain_eval.backends.openai_compat import OpenAICompatBackend, probe_openai_endpoint
from pretrain_eval.runners.executor import execute_eval_job
from pretrain_eval.schema import BackendConfig, JobRequest, SubjectMeta
from pretrain_eval.store import RepoStore
from pretrain_eval.web import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def _start_fake_openai_server(mode: str = "echo") -> tuple[HTTPServer, str]:
    """Spin up a tiny local HTTP server simulating vLLM (/completions echo) or chat-only API."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "fake-base-1b"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))

            if self.path == "/v1/completions":
                if mode == "chat_only":
                    self._send_json(404, {"error": "completions unsupported"})
                    return
                prompt = str(body.get("prompt", ""))
                if body.get("echo"):
                    # Tokenize by whitespace preserving exact char offsets
                    tokens: list[str] = []
                    offsets: list[int] = []
                    token_lps: list[float | None] = []
                    top_lps: list[dict[str, float] | None] = []
                    idx = 0
                    for part in prompt.split(" "):
                        tok = part if idx == 0 else " " + part
                        offsets.append(idx)
                        tokens.append(tok)
                        # Constant -ln(2) * len(bytes) => exact BPB = 1.0000!
                        if idx == 0:
                            token_lps.append(None)
                            top_lps.append(None)
                        else:
                            lp = -math.log(2.0) * len(tok.encode("utf-8"))
                            token_lps.append(lp)
                            top_lps.append({tok: lp})
                        idx += len(tok)
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "text": prompt,
                                    "logprobs": {
                                        "tokens": tokens,
                                        "token_logprobs": token_lps,
                                        "text_offset": offsets,
                                        "top_logprobs": top_lps,
                                    },
                                }
                            ]
                        },
                    )
                else:
                    self._send_json(200, {"choices": [{"text": " 42"}]})
                return

            if self.path == "/v1/chat/completions":
                self._send_json(
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": "chat-ok"}}]},
                )
                return

            self._send_json(404, {"error": "unknown route"})

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}/v1"


def test_openai_compat_echo_logprobs_and_exact_bpb() -> None:
    srv, base_url = _start_fake_openai_server(mode="echo")
    try:
        cfg = BackendConfig(
            type="openai_compat",
            model_ref="fake-base-1b",
            base_url=base_url,
            api_mode="completions",
        )
        probe = probe_openai_endpoint(cfg)
        assert probe.ok is True
        assert probe.capabilities.supports_prompt_logprobs is True
        assert "fake-base-1b" in probe.capabilities.available_models

        backend = OpenAICompatBackend(cfg)
        try:
            scored = backend.score_text("alpha beta gamma delta")
            # Server assigns -ln(2) per scored UTF-8 byte => exact BPB == 1.0
            bpb = -scored.total_logprob / (scored.num_bytes * math.log(2.0))
            assert bpb == pytest.approx(1.0, abs=1e-5)

            ll = backend.loglikelihood([("The answer is", " forty two")])
            assert len(ll) == 1
            lp, is_greedy = ll[0]
            assert lp == pytest.approx(-math.log(2.0) * len(b" forty two"), abs=1e-5)
            assert is_greedy is True

            gen = backend.generate(["2+2="], max_new_tokens=8)
            assert gen == [" 42"]
        finally:
            backend.close()
    finally:
        srv.shutdown()


def test_openai_compat_chat_only_capability_probe() -> None:
    srv, base_url = _start_fake_openai_server(mode="chat_only")
    try:
        cfg = BackendConfig(
            type="openai_compat",
            model_ref="fake-base-1b",
            base_url=base_url,
            api_mode="auto",
        )
        probe = probe_openai_endpoint(cfg)
        assert probe.ok is True
        assert probe.capabilities.supports_generate is True
        assert probe.capabilities.supports_prompt_logprobs is False

        backend = OpenAICompatBackend(cfg)
        try:
            assert backend.generate(["Hello"]) == ["chat-ok"]
        finally:
            backend.close()
    finally:
        srv.shutdown()


def test_native_bpb_executor_with_mock_backend(tmp_path: Path) -> None:
    store = RepoStore(
        root_dir=REPO_ROOT,
        results_dir=tmp_path / "results",
        configs_dir=REPO_ROOT / "configs",
    )
    req = JobRequest(
        subject=SubjectMeta(kind="pretrained", name="Mock-Base-1B", num_params=1_000_000_000),
        backend=BackendConfig(type="mock", model_ref="mock-base-1b"),
        suite="bpb_domains",
        limit=8,
        output_format="json",
        tags=["smoke"],
    )
    res, out_path = execute_eval_job(req, store, cache_dir=tmp_path / ".eval_cache")
    assert out_path.exists()
    assert "bpb/val_domains" in res.metrics
    assert res.metrics["bpb/val_domains"]["bpb"].higher_is_better is False
    # Multi-domain sample_val.jsonl produces per-domain breakdowns too
    assert "bpb/val_domains/web" in res.metrics
    assert "bpb/val_domains/code" in res.metrics
    # Sample diagnostics saved to gitignored cache
    sample_gz = tmp_path / ".eval_cache" / "samples" / f"{res.eval_id}.jsonl.gz"
    assert sample_gz.exists()


def test_web_app_demo_and_isolated_subprocess_job(tmp_path: Path) -> None:
    # 1. Verify demo dataset endpoints
    demo_app = create_app(
        root_dir=REPO_ROOT,
        results_dir=REPO_ROOT / "examples" / "demo_results",
        configs_dir=REPO_ROOT / "configs",
        cache_dir=tmp_path / "demo_cache",
    )
    with TestClient(demo_app) as client:
        assert client.get("/").status_code == 200
        status = client.get("/api/status").json()
        assert status["store"]["total_evals"] == 14
        assert status["store"]["validation_issues"] == []

        curves = client.get("/api/curves", params={"metrics": "bpb/val_domains::bpb", "x_axis": "step"}).json()
        assert len(curves["series"]) == 2
        assert len(curves["baselines"]) == 4

        lb = client.get("/api/leaderboard", params={"run_mode": "best"}).json()
        assert len(lb["rows"]) == 6  # 4 pretrained + 2 runs (best ckpt each)

        diff = client.get(
            "/api/diff",
            params={"a": "demo_llm-1b-baseline_step_20000", "b": "demo_llm-1b-curated-v2_step_20000"},
        ).json()
        assert any(r["task"] == "bpb/val_domains" and r["improved"] is True for r in diff["rows"])

    # 2. End-to-end isolated worker subprocess job + checkpoint sweep in clean temp results dir
    work_app = create_app(
        root_dir=REPO_ROOT,
        results_dir=tmp_path / "results",
        configs_dir=REPO_ROOT / "configs",
        cache_dir=tmp_path / "cache",
    )
    with TestClient(work_app) as client:
        resp = client.post(
            "/api/jobs",
            json={
                "subject": {
                    "kind": "checkpoint",
                    "name": "e2e-run@step-1000",
                    "run_id": "e2e-run",
                    "step": 1000,
                    "tokens_seen": 2_000_000_000,
                    "num_params": 500_000_000,
                },
                "backend": {"type": "mock", "model_ref": "mock-e2e-1000"},
                "suite": "bpb_domains",
                "limit": 4,
                "output_format": "json",
            },
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        # Wait for isolated subprocess worker to finish
        deadline = time.time() + 20.0
        final_job = None
        while time.time() < deadline:
            cur = client.get(f"/api/jobs/{job_id}").json()["job"]
            if cur["status"] in ("completed", "failed", "canceled"):
                final_job = cur
                break
            time.sleep(0.15)

        assert final_job is not None
        assert final_job["status"] == "completed", f"Job failed: {final_job}"
        assert final_job["result_eval_id"] is not None

        # Verify result is indexed immediately
        results = client.get("/api/results").json()
        assert len(results) == 1
        assert results[0]["eval_id"] == final_job["result_eval_id"]

        # Test checkpoint sweep skipping already-evaluated step_1000 and submitting step_2000
        ckpts = tmp_path / "ckpts"
        (ckpts / "step_1000").mkdir(parents=True)
        (ckpts / "step_2000").mkdir(parents=True)

        sweep_resp = client.post(
            "/api/jobs/sweep",
            json={
                "directory": str(ckpts),
                "glob_pattern": "step_*",
                "run_id": "e2e-run",
                "tokens_per_step": 2_000_000,
                "backend_template": {"type": "mock", "model_ref": "placeholder"},
                "suite": "bpb_domains",
                "limit": 4,
                "skip_existing": True,
            },
        )
        assert sweep_resp.status_code == 200
        sweep_data = sweep_resp.json()
        assert sweep_data["skipped"] == ["step_1000"]
        assert len(sweep_data["submitted"]) == 1

        sweep_job_id = sweep_data["submitted"][0]["job_id"]
        deadline = time.time() + 20.0
        while time.time() < deadline:
            cur = client.get(f"/api/jobs/{sweep_job_id}").json()["job"]
            if cur["status"] in ("completed", "failed", "canceled"):
                assert cur["status"] == "completed", f"Sweep job failed: {cur}"
                break
            time.sleep(0.15)

        assert len(client.get("/api/results").json()) == 2
