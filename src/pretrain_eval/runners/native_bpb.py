from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pretrain_eval.backends.base import ModelBackend
from pretrain_eval.schema import MetricValue, SuiteTaskSpec

ProgressCallback = Callable[[str, int, int, str], None]

LN2 = math.log(2.0)


def _load_documents(
    task: SuiteTaskSpec,
    root_dir: Path,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    eff_limit = limit if limit is not None else task.limit

    if task.dataset_path:
        path = Path(task.dataset_path)
        if not path.is_absolute():
            path = (root_dir / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"BPB dataset file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    text = str(row.get(task.text_field, ""))
                    domain = str(row.get(task.domain_field, "")) if task.domain_field else ""
                    if task.domain_filter and domain != task.domain_filter:
                        continue
                    if text.strip():
                        docs.append({"text": text, "domain": domain or None, "id": row.get("id")})
                        if eff_limit and len(docs) >= eff_limit:
                            break
        elif suffix == ".txt":
            raw = path.read_text(encoding="utf-8")
            # Split double-newline paragraphs or treat whole file as one doc
            chunks = [c.strip() for c in raw.split("\n\n") if c.strip()] or [raw.strip()]
            for idx, chunk in enumerate(chunks):
                docs.append({"text": chunk, "domain": task.domain_filter, "id": str(idx)})
                if eff_limit and len(docs) >= eff_limit:
                    break
        elif suffix == ".parquet":
            try:
                import pyarrow.parquet as pq  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Reading .parquet datasets requires pyarrow (or install `uv sync --extra hf`)."
                ) from exc
            table = pq.read_table(path)
            for row in table.to_pylist():
                text = str(row.get(task.text_field, ""))
                domain = str(row.get(task.domain_field, "")) if task.domain_field else ""
                if task.domain_filter and domain != task.domain_filter:
                    continue
                if text.strip():
                    docs.append({"text": text, "domain": domain or None, "id": row.get("id")})
                    if eff_limit and len(docs) >= eff_limit:
                        break
        else:
            raise ValueError(f"Unsupported BPB dataset format: {path.suffix}")
        return docs

    if task.hf_dataset:
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFace datasets not installed. Run: uv sync --extra hf"
            ) from exc
        ds = load_dataset(
            task.hf_dataset,
            task.hf_subset,
            split=task.hf_split,
            streaming=True,
        )
        for idx, row in enumerate(ds):
            text = str(row.get(task.text_field, ""))
            domain = str(row.get(task.domain_field, "")) if task.domain_field else ""
            if task.domain_filter and domain != task.domain_filter:
                continue
            if text.strip():
                docs.append({"text": text, "domain": domain or None, "id": str(idx)})
                if eff_limit and len(docs) >= eff_limit:
                    break
        return docs

    raise ValueError(
        f"Native BPB task '{task.name}' must specify either 'dataset_path' or 'hf_dataset'."
    )


def _compute_bpb_metrics(
    doc_records: list[dict[str, Any]],
    position_buckets: list[tuple[int, int]],
) -> dict[str, MetricValue]:
    total_lp = sum(d["total_logprob"] for d in doc_records)
    total_tokens = sum(d["num_tokens"] for d in doc_records)
    total_bytes = sum(d["num_bytes"] for d in doc_records)
    n_docs = len(doc_records)

    if total_bytes <= 0 or total_tokens <= 0:
        return {}

    bpb = -total_lp / (total_bytes * LN2)
    nll_tok = -total_lp / total_tokens
    ppl = math.exp(min(nll_tok, 50.0))
    bytes_per_tok = total_bytes / total_tokens

    # Weighted-by-doc standard error of per-doc BPB
    doc_bpbs = [
        -d["total_logprob"] / (d["num_bytes"] * LN2)
        for d in doc_records
        if d["num_bytes"] > 0
    ]
    bpb_stderr: float | None = None
    if len(doc_bpbs) >= 2:
        mean_d = sum(doc_bpbs) / len(doc_bpbs)
        var = sum((x - mean_d) ** 2 for x in doc_bpbs) / (len(doc_bpbs) - 1)
        bpb_stderr = math.sqrt(var / len(doc_bpbs))

    metrics: dict[str, MetricValue] = {
        "bpb": MetricValue(
            value=round(bpb, 6),
            stderr=round(bpb_stderr, 6) if bpb_stderr is not None else None,
            samples=n_docs,
            higher_is_better=False,
            unit="bits/byte",
        ),
        "nll_per_token": MetricValue(
            value=round(nll_tok, 6),
            samples=n_docs,
            higher_is_better=False,
            unit="nats/tok",
        ),
        "perplexity": MetricValue(
            value=round(ppl, 4),
            samples=n_docs,
            higher_is_better=False,
        ),
        "bytes_per_token": MetricValue(
            value=round(bytes_per_tok, 4),
            samples=n_docs,
            higher_is_better=True,
            unit="B/tok",
        ),
    }

    # Position-bucketed BPB for detecting context-window / RoPE degradation
    for lo, hi in position_buckets:
        b_lp = 0.0
        b_bytes = 0
        b_toks = 0
        for d in doc_records:
            for pos, lp, blen in d.get("token_records", []):
                if lo <= pos < hi:
                    b_lp += lp
                    b_bytes += blen
                    b_toks += 1
        if b_bytes > 0 and b_toks >= 5:
            bucket_bpb = -b_lp / (b_bytes * LN2)
            metrics[f"bpb_pos_{lo}_{hi}"] = MetricValue(
                value=round(bucket_bpb, 6),
                samples=b_toks,
                higher_is_better=False,
                unit="bits/byte",
            )

    return metrics


def run_native_bpb_task(
    backend: ModelBackend,
    task: SuiteTaskSpec,
    *,
    root_dir: Path,
    limit: int | None = None,
    progress_cb: ProgressCallback | None = None,
) -> tuple[dict[str, dict[str, MetricValue]], list[dict[str, Any]]]:
    """Run tokenizer-agnostic BPB evaluation, returning metrics (overall + per-domain) and sample logs."""
    docs = _load_documents(task, root_dir=root_dir, limit=limit)
    if not docs:
        raise ValueError(f"No documents loaded for native BPB task '{task.name}'.")

    total = len(docs)
    doc_records: list[dict[str, Any]] = []
    sample_logs: list[dict[str, Any]] = []
    running_lp = 0.0
    running_bytes = 0

    for idx, doc in enumerate(docs, start=1):
        res = backend.score_text(
            doc["text"],
            max_seq_len=task.max_seq_len,
            stride=task.stride,
        )
        running_lp += res.total_logprob
        running_bytes += res.num_bytes
        rec = {
            "id": doc.get("id", str(idx - 1)),
            "domain": doc.get("domain"),
            "total_logprob": res.total_logprob,
            "num_tokens": res.num_tokens,
            "num_bytes": res.num_bytes,
            "token_records": res.token_records,
        }
        doc_records.append(rec)

        doc_bpb = (-res.total_logprob / (res.num_bytes * LN2)) if res.num_bytes > 0 else None
        sample_logs.append(
            {
                "task": task.name,
                "doc_id": rec["id"],
                "domain": rec["domain"],
                "bpb": round(doc_bpb, 6) if doc_bpb is not None else None,
                "num_tokens": res.num_tokens,
                "num_bytes": res.num_bytes,
                "text_preview": doc["text"][:160],
            }
        )

        if progress_cb is not None:
            cur_bpb = (-running_lp / (running_bytes * LN2)) if running_bytes > 0 else 0.0
            progress_cb(task.name, idx, total, f"BPB={cur_bpb:.4f}")

    out_metrics: dict[str, dict[str, MetricValue]] = {}
    overall = _compute_bpb_metrics(doc_records, task.position_buckets)
    if overall:
        out_metrics[task.name] = overall

    # If the dataset carries multiple domains and no single domain_filter was set, emit per-domain BPB
    if not task.domain_filter:
        by_domain: dict[str, list[dict[str, Any]]] = {}
        for rec in doc_records:
            dom = rec.get("domain")
            if dom:
                by_domain.setdefault(str(dom), []).append(rec)
        if len(by_domain) > 1:
            for dom, dom_recs in sorted(by_domain.items()):
                dom_metrics = _compute_bpb_metrics(dom_recs, task.position_buckets)
                if dom_metrics:
                    out_metrics[f"{task.name}/{dom}"] = dom_metrics

    return out_metrics, sample_logs
