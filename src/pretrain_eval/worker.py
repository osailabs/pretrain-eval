from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

from pretrain_eval.runners.executor import execute_eval_job
from pretrain_eval.schema import JobRequest
from pretrain_eval.store import RepoStore

EVENT_PREFIX = "__PRETRAIN_EVAL_EVENT__:"


def _emit_event(payload: dict[str, Any]) -> None:
    sys.stdout.write(EVENT_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated pretrain-eval worker process.")
    parser.add_argument("--spec", required=True, help="Path to job spec JSON file.")
    args = parser.parse_args(argv)

    spec_path = Path(args.spec)
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        root_dir = Path(spec["root_dir"])
        results_dir = Path(spec["results_dir"])
        configs_dir = Path(spec["configs_dir"])
        cache_dir = Path(spec["cache_dir"])

        request = JobRequest.model_validate(spec["request"])
        # Ephemeral API key is supplied strictly via process env, never inside spec JSON
        env_key = os.environ.get("PRETRAIN_EVAL_API_KEY")
        if env_key:
            request.ephemeral_api_key = env_key

        store = RepoStore(
            root_dir=root_dir,
            results_dir=results_dir,
            configs_dir=configs_dir,
        )
        execute_eval_job(
            request,
            store,
            cache_dir=cache_dir,
            event_cb=_emit_event,
        )
        return 0
    except KeyboardInterrupt:
        _emit_event({"type": "error", "error": "Canceled by interrupt."})
        return 130
    except Exception as exc:
        tb = traceback.format_exc()
        _emit_event({"type": "log", "message": tb})
        _emit_event({"type": "error", "error": f"{exc.__class__.__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
