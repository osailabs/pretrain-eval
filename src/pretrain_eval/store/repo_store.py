from __future__ import annotations

import math
import re
import threading
from pathlib import Path
from typing import Any, Literal

from pretrain_eval.schema import (
    BackendPreset,
    CheckpointCandidate,
    EvalResult,
    IndexedEval,
    MetricValue,
    OutputFormat,
    RunMeta,
    SuiteConfig,
    ValidationIssue,
)
from pretrain_eval.store.formats import (
    SUPPORTED_EXTENSIONS,
    read_structured_file,
    slugify,
    write_structured_file,
)

_STEP_PATTERNS = [
    re.compile(r"(?:step|steps|ckpt|checkpoint|iter|iteration)[_-]?0*(\d+)", re.IGNORECASE),
    re.compile(r"(?:^|[/\\_-])0*(\d+)(?:k)$", re.IGNORECASE),
    re.compile(r"(\d+)$"),
]

_RUN_META_STEMS = {"run", "run_meta", "meta"}


def parse_step_from_name(name: str) -> int | None:
    stem = Path(name).stem
    for idx, pattern in enumerate(_STEP_PATTERNS):
        match = pattern.search(stem)
        if match:
            val = int(match.group(1))
            if idx == 1:
                return val * 1000
            return val
    return None


class RepoStore:
    """Git-native store for eval results (JSON/YAML/TOML) and declarative configs."""

    def __init__(
        self,
        root_dir: Path | str,
        results_dir: Path | str | None = None,
        configs_dir: Path | str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.results_dir = (
            Path(results_dir).resolve() if results_dir is not None else self.root_dir / "results"
        )
        self.configs_dir = (
            Path(configs_dir).resolve() if configs_dir is not None else self.root_dir / "configs"
        )
        self._lock = threading.RLock()
        self._fingerprint: tuple[tuple[str, int, int], ...] = ()
        self._evals: dict[str, IndexedEval] = {}
        self._runs: dict[str, RunMeta] = {}
        self._issues: list[ValidationIssue] = []
        self._suites: dict[str, SuiteConfig] = {}
        self._backend_presets: list[BackendPreset] = []
        self.refresh(force=True)

    def _compute_fingerprint(self) -> tuple[tuple[str, int, int], ...]:
        entries: list[tuple[str, int, int]] = []
        for base in (self.results_dir, self.configs_dir):
            if not base.exists():
                continue
            for path in sorted(base.rglob("*")):
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    try:
                        st = path.stat()
                        entries.append((str(path), st.st_mtime_ns, st.st_size))
                    except OSError:
                        continue
        return tuple(entries)

    def refresh_if_changed(self) -> bool:
        with self._lock:
            fp = self._compute_fingerprint()
            if fp != self._fingerprint:
                self._load_all(fp)
                return True
            return False

    def refresh(self, force: bool = True) -> None:
        with self._lock:
            fp = self._compute_fingerprint()
            if force or fp != self._fingerprint:
                self._load_all(fp)

    def _rel_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root_dir).as_posix()
        except ValueError:
            try:
                return path.resolve().relative_to(self.results_dir).as_posix()
            except ValueError:
                return path.as_posix()

    def _load_all(self, fingerprint: tuple[tuple[str, int, int], ...]) -> None:
        evals: dict[str, IndexedEval] = {}
        runs_by_dir: dict[Path, RunMeta] = {}
        runs_by_id: dict[str, RunMeta] = {}
        issues: list[ValidationIssue] = []

        if self.results_dir.exists():
            result_files: list[Path] = []
            for path in sorted(self.results_dir.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                if path.stem.lower() in _RUN_META_STEMS:
                    try:
                        raw, _ = read_structured_file(path)
                        if "run_id" not in raw:
                            raw["run_id"] = path.parent.name
                        meta = RunMeta.model_validate(raw)
                        runs_by_dir[path.parent.resolve()] = meta
                        runs_by_id[meta.run_id] = meta
                    except Exception as exc:
                        issues.append(ValidationIssue(path=self._rel_path(path), error=str(exc)))
                else:
                    result_files.append(path)

            for path in result_files:
                try:
                    raw, fmt = read_structured_file(path)
                    # Inherit optional run.yaml metadata if present in same directory
                    dir_meta = runs_by_dir.get(path.parent.resolve())
                    result = EvalResult.model_validate(raw)
                    run_meta = dir_meta or (
                        runs_by_id.get(result.subject.run_id) if result.subject.run_id else None
                    )
                    if run_meta is not None:
                        result = self._apply_run_meta(result, run_meta)

                    eval_id = result.eval_id
                    if eval_id in evals:
                        issues.append(
                            ValidationIssue(
                                path=self._rel_path(path),
                                error=f"Duplicate eval_id '{eval_id}' (already loaded from {evals[eval_id].source_path})",
                            )
                        )
                        continue

                    st = path.stat()
                    evals[eval_id] = IndexedEval(
                        result=result,
                        source_path=self._rel_path(path),
                        source_format=fmt,
                        mtime=st.st_mtime,
                        run_meta=run_meta,
                    )
                except Exception as exc:
                    issues.append(ValidationIssue(path=self._rel_path(path), error=str(exc)))

        suites: dict[str, SuiteConfig] = {}
        suites_dir = self.configs_dir / "suites"
        if suites_dir.exists():
            for path in sorted(suites_dir.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                try:
                    raw, _ = read_structured_file(path)
                    suite = SuiteConfig.model_validate(raw)
                    suites[suite.name] = suite
                except Exception as exc:
                    issues.append(ValidationIssue(path=self._rel_path(path), error=str(exc)))

        presets: list[BackendPreset] = []
        backends_dir = self.configs_dir / "backends"
        if backends_dir.exists():
            for path in sorted(backends_dir.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                try:
                    raw, _ = read_structured_file(path)
                    items = raw.get("presets", []) if isinstance(raw, dict) else []
                    for item in items:
                        presets.append(BackendPreset.model_validate(item))
                except Exception as exc:
                    issues.append(ValidationIssue(path=self._rel_path(path), error=str(exc)))

        self._evals = evals
        self._runs = runs_by_id
        self._issues = issues
        self._suites = suites
        self._backend_presets = presets
        self._fingerprint = fingerprint

    @staticmethod
    def _apply_run_meta(result: EvalResult, run_meta: RunMeta) -> EvalResult:
        subj = result.subject.model_copy()
        if subj.family is None and run_meta.family is not None:
            subj.family = run_meta.family
        if subj.num_params is None and run_meta.num_params is not None:
            subj.num_params = run_meta.num_params
        if subj.active_params is None and run_meta.active_params is not None:
            subj.active_params = run_meta.active_params
        if subj.tokenizer_id is None and run_meta.tokenizer_id is not None:
            subj.tokenizer_id = run_meta.tokenizer_id
        merged_tags = list(dict.fromkeys([*run_meta.tags, *result.tags]))
        return result.model_copy(update={"subject": subj, "tags": merged_tags})

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------
    def target_path_for_result(self, result: EvalResult, fmt: OutputFormat = "json") -> Path:
        suite_slug = slugify(result.eval_config.suite or "custom")
        short_id = slugify(result.eval_id)[-8:]
        ext = f".{fmt}"
        if result.subject.kind == "checkpoint":
            run_slug = slugify(result.subject.run_id or result.subject.name)
            if result.subject.step is not None:
                fname = f"step_{result.subject.step:08d}_{suite_slug}_{short_id}{ext}"
            else:
                ts = result.created_at.strftime("%Y%m%dT%H%M%SZ")
                fname = f"{ts}_{suite_slug}_{short_id}{ext}"
            return self.results_dir / "runs" / run_slug / fname

        model_slug = slugify(result.subject.name)
        date_str = result.created_at.strftime("%Y-%m-%d")
        fname = f"{date_str}_{suite_slug}_{short_id}{ext}"
        return self.results_dir / "baselines" / model_slug / fname

    def save_result(
        self,
        result: EvalResult,
        fmt: OutputFormat = "json",
        path: Path | None = None,
    ) -> Path:
        out_path = path or self.target_path_for_result(result, fmt=fmt)
        payload = result.model_dump(mode="json")
        write_structured_file(out_path, payload, fmt=fmt)
        self.refresh(force=True)
        return out_path

    def save_run_meta(self, meta: RunMeta, fmt: OutputFormat = "yaml") -> Path:
        run_slug = slugify(meta.run_id)
        out_path = self.results_dir / "runs" / run_slug / f"run.{fmt}"
        payload = meta.model_dump(mode="json")
        write_structured_file(out_path, payload, fmt=fmt)
        self.refresh(force=True)
        return out_path

    # ------------------------------------------------------------------
    # Read & Query operations
    # ------------------------------------------------------------------
    def get_issues(self) -> list[ValidationIssue]:
        self.refresh_if_changed()
        with self._lock:
            return list(self._issues)

    def get_suites(self) -> list[SuiteConfig]:
        self.refresh_if_changed()
        with self._lock:
            return sorted(self._suites.values(), key=lambda s: s.name)

    def get_suite(self, name: str) -> SuiteConfig | None:
        self.refresh_if_changed()
        with self._lock:
            return self._suites.get(name)

    def get_backend_presets(self) -> list[BackendPreset]:
        self.refresh_if_changed()
        with self._lock:
            return list(self._backend_presets)

    def get_runs(self) -> list[dict[str, Any]]:
        self.refresh_if_changed()
        with self._lock:
            grouped: dict[str, list[IndexedEval]] = {}
            for item in self._evals.values():
                if item.result.subject.kind == "checkpoint" and item.result.subject.run_id:
                    grouped.setdefault(item.result.subject.run_id, []).append(item)

            out: list[dict[str, Any]] = []
            for run_id, items in sorted(grouped.items()):
                items.sort(
                    key=lambda x: (
                        x.result.subject.step if x.result.subject.step is not None else -1,
                        x.result.created_at,
                    )
                )
                meta = self._runs.get(run_id)
                latest = items[-1].result
                steps = [i.result.subject.step for i in items if i.result.subject.step is not None]
                tokens = [
                    i.result.subject.tokens_seen
                    for i in items
                    if i.result.subject.tokens_seen is not None
                ]
                out.append(
                    {
                        "run_id": run_id,
                        "family": (meta.family if meta else None) or latest.subject.family,
                        "description": meta.description if meta else "",
                        "num_params": (meta.num_params if meta else None)
                        or latest.subject.num_params,
                        "active_params": (meta.active_params if meta else None)
                        or latest.subject.active_params,
                        "architecture": meta.architecture if meta else None,
                        "data_mix": meta.data_mix if meta else None,
                        "tags": sorted({t for i in items for t in i.result.tags}),
                        "eval_count": len(items),
                        "min_step": min(steps) if steps else None,
                        "max_step": max(steps) if steps else None,
                        "max_tokens_seen": max(tokens) if tokens else None,
                        "suites": sorted(
                            {i.result.eval_config.suite for i in items if i.result.eval_config.suite}
                        ),
                        "latest_created_at": latest.created_at.isoformat(),
                    }
                )
            return out

    def get_eval(self, eval_id: str) -> IndexedEval | None:
        self.refresh_if_changed()
        with self._lock:
            return self._evals.get(eval_id)

    def read_raw_file(self, eval_id: str) -> tuple[str, OutputFormat] | None:
        item = self.get_eval(eval_id)
        if item is None:
            return None
        abs_path = (self.root_dir / item.source_path).resolve()
        if not abs_path.exists():
            abs_path = (self.results_dir / item.source_path).resolve()
        if not abs_path.exists():
            return None
        return abs_path.read_text(encoding="utf-8"), item.source_format

    def list_evals(
        self,
        *,
        kind: Literal["pretrained", "checkpoint"] | None = None,
        run_id: str | None = None,
        family: str | None = None,
        suite: str | None = None,
        tag: str | None = None,
        search: str | None = None,
    ) -> list[IndexedEval]:
        self.refresh_if_changed()
        with self._lock:
            items = list(self._evals.values())

        filtered: list[IndexedEval] = []
        q = search.lower().strip() if search else None
        for item in items:
            r = item.result
            if kind and r.subject.kind != kind:
                continue
            if run_id and r.subject.run_id != run_id:
                continue
            if family and r.subject.family != family:
                continue
            if suite and r.eval_config.suite != suite:
                continue
            if tag and tag not in r.tags:
                continue
            if q:
                haystack = " ".join(
                    filter(
                        None,
                        [
                            r.eval_id,
                            r.subject.name,
                            r.subject.run_id,
                            r.subject.family,
                            r.backend.model_ref,
                            r.eval_config.suite,
                            " ".join(r.tags),
                            r.notes,
                            item.source_path,
                        ],
                    )
                ).lower()
                if q not in haystack:
                    continue
            filtered.append(item)

        filtered.sort(key=lambda x: x.result.created_at, reverse=True)
        return filtered

    def list_metrics_catalog(self) -> list[dict[str, Any]]:
        self.refresh_if_changed()
        with self._lock:
            catalog: dict[tuple[str, str], dict[str, Any]] = {}
            for item in self._evals.values():
                for task, metrics in item.result.metrics.items():
                    for m_name, m_val in metrics.items():
                        key = (task, m_name)
                        if key not in catalog:
                            catalog[key] = {
                                "key": f"{task}::{m_name}",
                                "task": task,
                                "metric": m_name,
                                "higher_is_better": m_val.higher_is_better,
                                "unit": m_val.unit,
                                "count": 0,
                                "checkpoint_count": 0,
                                "pretrained_count": 0,
                            }
                        catalog[key]["count"] += 1
                        if item.result.subject.kind == "checkpoint":
                            catalog[key]["checkpoint_count"] += 1
                        else:
                            catalog[key]["pretrained_count"] += 1
            return sorted(catalog.values(), key=lambda x: (x["task"], x["metric"]))

    @staticmethod
    def _extract_metric_score(
        result: EvalResult, metric_keys: list[str]
    ) -> tuple[float | None, float | None, bool, int]:
        """Extract single metric or equal-weight composite average over task::metric keys."""
        vals: list[float] = []
        stderrs: list[float] = []
        directions: list[bool] = []
        for raw_key in metric_keys:
            if "::" not in raw_key:
                continue
            task, m_name = raw_key.split("::", 1)
            mv = result.get_metric(task, m_name)
            if mv is not None:
                vals.append(mv.value)
                directions.append(mv.higher_is_better)
                if mv.stderr is not None:
                    stderrs.append(mv.stderr)
        if not vals:
            return None, None, True, 0
        # Require all keys for composite average so partial suites don't skew means
        if len(metric_keys) > 1 and len(vals) < len(metric_keys):
            return None, None, directions[0], len(vals)
        mean_val = sum(vals) / len(vals)
        comb_stderr: float | None = None
        if len(stderrs) == len(vals):
            comb_stderr = math.sqrt(sum(s * s for s in stderrs)) / len(vals)
        higher = directions[0] if all(d == directions[0] for d in directions) else True
        return mean_val, comb_stderr, higher, len(vals)

    def get_curves(
        self,
        metric_keys: list[str],
        x_axis: Literal["step", "tokens_seen", "flops", "created_at"] = "step",
        run_ids: list[str] | None = None,
        baseline_eval_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        self.refresh_if_changed()
        with self._lock:
            items = list(self._evals.values())

        series_map: dict[str, list[dict[str, Any]]] = {}
        baselines: list[dict[str, Any]] = []
        higher_is_better = True

        for item in items:
            r = item.result
            score, stderr, hib, _ = self._extract_metric_score(r, metric_keys)
            if score is None:
                continue
            higher_is_better = hib

            if r.subject.kind == "pretrained":
                if baseline_eval_ids is not None and r.eval_id not in baseline_eval_ids:
                    continue
                baselines.append(
                    {
                        "eval_id": r.eval_id,
                        "name": r.subject.name,
                        "family": r.subject.family,
                        "value": score,
                        "stderr": stderr,
                        "num_params": r.subject.num_params,
                        "active_params": r.subject.active_params,
                        "suite": r.eval_config.suite,
                        "source_path": item.source_path,
                    }
                )
                continue

            rid = r.subject.run_id or r.subject.name
            if run_ids is not None and rid not in run_ids:
                continue

            x_val: float | str | None
            if x_axis == "step":
                x_val = r.subject.step
            elif x_axis == "tokens_seen":
                x_val = r.subject.tokens_seen
            elif x_axis == "flops":
                x_val = r.subject.effective_flops()
            else:
                x_val = r.created_at.isoformat()

            if x_val is None:
                continue

            series_map.setdefault(rid, []).append(
                {
                    "eval_id": r.eval_id,
                    "x": x_val,
                    "y": score,
                    "stderr": stderr,
                    "step": r.subject.step,
                    "tokens_seen": r.subject.tokens_seen,
                    "flops": r.subject.effective_flops(),
                    "created_at": r.created_at.isoformat(),
                    "name": r.subject.name,
                    "suite": r.eval_config.suite,
                    "tags": r.tags,
                    "source_path": item.source_path,
                }
            )

        series = []
        for rid, points in sorted(series_map.items()):
            points.sort(key=lambda p: (p["x"], p["created_at"]))
            meta = self._runs.get(rid)
            series.append(
                {
                    "run_id": rid,
                    "family": meta.family if meta else None,
                    "num_params": meta.num_params if meta else None,
                    "description": meta.description if meta else "",
                    "points": points,
                }
            )

        baselines.sort(key=lambda b: b["value"], reverse=higher_is_better)
        return {
            "metric_keys": metric_keys,
            "x_axis": x_axis,
            "higher_is_better": higher_is_better,
            "series": series,
            "baselines": baselines,
        }

    def get_leaderboard(
        self,
        metric_keys: list[str] | None = None,
        run_mode: Literal["best", "latest", "all"] = "best",
        pareto_x: Literal["num_params", "active_params", "tokens_seen", "flops"] = "num_params",
        sort_by: str | None = None,
    ) -> dict[str, Any]:
        self.refresh_if_changed()
        catalog = self.list_metrics_catalog()
        if not metric_keys:
            # Pick sensible primary metrics (prefer acc_norm / bpb / exact_match / acc)
            priority = {"acc_norm": 0, "bpb": 1, "exact_match": 2, "pass@1": 3, "acc": 4}
            per_task: dict[str, dict[str, Any]] = {}
            for entry in catalog:
                t = entry["task"]
                rank = priority.get(entry["metric"], 10)
                if t not in per_task or rank < priority.get(per_task[t]["metric"], 10):
                    per_task[t] = entry
            metric_keys = [v["key"] for v in sorted(per_task.values(), key=lambda x: x["task"])]

        key_directions: dict[str, bool] = {
            c["key"]: c["higher_is_better"] for c in catalog
        }

        with self._lock:
            items = list(self._evals.values())

        def make_row(item: IndexedEval) -> dict[str, Any]:
            r = item.result
            scores: dict[str, dict[str, Any]] = {}
            norm_components: list[float] = []
            for mk in metric_keys:
                if "::" not in mk:
                    continue
                task, m_name = mk.split("::", 1)
                mv = r.get_metric(task, m_name)
                if mv is not None:
                    scores[mk] = {
                        "value": mv.value,
                        "stderr": mv.stderr,
                        "higher_is_better": mv.higher_is_better,
                    }
                    if mv.higher_is_better:
                        norm_components.append(mv.value)

            avg_score = sum(norm_components) / len(norm_components) if norm_components else None
            return {
                "eval_id": r.eval_id,
                "kind": r.subject.kind,
                "name": r.subject.name,
                "family": r.subject.family,
                "run_id": r.subject.run_id,
                "step": r.subject.step,
                "tokens_seen": r.subject.tokens_seen,
                "flops": r.subject.effective_flops(),
                "num_params": r.subject.num_params,
                "active_params": r.subject.active_params or r.subject.num_params,
                "backend_type": r.backend.type,
                "suite": r.eval_config.suite,
                "created_at": r.created_at.isoformat(),
                "tags": r.tags,
                "source_path": item.source_path,
                "source_format": item.source_format,
                "scores": scores,
                "avg_score": avg_score,
            }

        pretrained_rows: list[dict[str, Any]] = []
        run_groups: dict[str, list[dict[str, Any]]] = {}

        for item in items:
            row = make_row(item)
            if row["kind"] == "pretrained" or run_mode == "all":
                pretrained_rows.append(row)
            else:
                rid = row["run_id"] or row["name"]
                run_groups.setdefault(rid, []).append(row)

        selected_run_rows: list[dict[str, Any]] = []
        target_key = sort_by or (metric_keys[0] if len(metric_keys) == 1 else "avg_score")
        higher_primary = key_directions.get(target_key, True)

        for _rid, rows in run_groups.items():
            if run_mode == "latest":
                rows.sort(
                    key=lambda r: (
                        r["step"] if r["step"] is not None else -1,
                        r["created_at"],
                    )
                )
                selected_run_rows.append(rows[-1])
            else:  # best
                def _score_of(row: dict[str, Any]) -> float:
                    if target_key == "avg_score":
                        v = row["avg_score"]
                    else:
                        s = row["scores"].get(target_key)
                        v = s["value"] if s else None
                    if v is None:
                        return float("-inf") if higher_primary else float("inf")
                    return v

                best_row = (
                    max(rows, key=_score_of) if higher_primary else min(rows, key=_score_of)
                )
                selected_run_rows.append(best_row)

        all_rows = pretrained_rows + selected_run_rows

        def _sort_val(row: dict[str, Any]) -> tuple[int, float]:
            if target_key == "avg_score":
                v = row["avg_score"]
            else:
                s = row["scores"].get(target_key)
                v = s["value"] if s else None
            if v is None:
                return (1, 0.0)
            return (0, -v if higher_primary else v)

        all_rows.sort(key=_sort_val)

        # Compute Pareto frontier on (pareto_x minimize, target_key optimize)
        pareto_points: list[tuple[int, float, float]] = []
        for idx, row in enumerate(all_rows):
            xv = row.get(pareto_x)
            if target_key == "avg_score":
                yv = row["avg_score"]
            else:
                s = row["scores"].get(target_key)
                yv = s["value"] if s else None
            if xv is not None and xv > 0 and yv is not None:
                pareto_points.append((idx, float(xv), float(yv)))

        pareto_indices: set[int] = set()
        pareto_points.sort(key=lambda t: t[1])
        best_so_far = float("-inf") if higher_primary else float("inf")
        for idx, _xv, yv in pareto_points:
            if (higher_primary and yv > best_so_far) or (not higher_primary and yv < best_so_far):
                pareto_indices.add(idx)
                best_so_far = yv

        for idx, row in enumerate(all_rows):
            row["is_pareto"] = idx in pareto_indices

        return {
            "metric_keys": metric_keys,
            "key_directions": {k: key_directions.get(k, True) for k in metric_keys},
            "run_mode": run_mode,
            "sort_by": target_key,
            "higher_is_better": higher_primary,
            "pareto_x": pareto_x,
            "rows": all_rows,
        }

    def diff_results(self, eval_id_a: str, eval_id_b: str) -> dict[str, Any]:
        item_a = self.get_eval(eval_id_a)
        item_b = self.get_eval(eval_id_b)
        if item_a is None or item_b is None:
            missing = eval_id_a if item_a is None else eval_id_b
            raise KeyError(f"Eval result not found: {missing}")

        res_a, res_b = item_a.result, item_b.result
        all_tasks = sorted(set(res_a.metrics.keys()) | set(res_b.metrics.keys()))
        rows: list[dict[str, Any]] = []

        for task in all_tasks:
            ma_map = res_a.metrics.get(task, {})
            mb_map = res_b.metrics.get(task, {})
            for m_name in sorted(set(ma_map.keys()) | set(mb_map.keys())):
                va: MetricValue | None = ma_map.get(m_name)
                vb: MetricValue | None = mb_map.get(m_name)
                higher = (
                    vb.higher_is_better
                    if vb is not None
                    else (va.higher_is_better if va is not None else True)
                )
                delta = (vb.value - va.value) if (va is not None and vb is not None) else None
                rel_pct = (
                    (delta / abs(va.value) * 100.0)
                    if (delta is not None and va is not None and va.value != 0)
                    else None
                )
                z_score: float | None = None
                if (
                    delta is not None
                    and va is not None
                    and vb is not None
                    and va.stderr is not None
                    and vb.stderr is not None
                ):
                    denom = math.sqrt(va.stderr**2 + vb.stderr**2)
                    if denom > 0:
                        z_score = delta / denom
                improved = (
                    None
                    if delta is None or delta == 0
                    else (delta > 0 if higher else delta < 0)
                )
                rows.append(
                    {
                        "task": task,
                        "metric": m_name,
                        "higher_is_better": higher,
                        "a_value": va.value if va else None,
                        "a_stderr": va.stderr if va else None,
                        "b_value": vb.value if vb else None,
                        "b_stderr": vb.stderr if vb else None,
                        "delta": delta,
                        "rel_pct": rel_pct,
                        "z_score": z_score,
                        "significant": (abs(z_score) >= 1.96) if z_score is not None else None,
                        "improved": improved,
                    }
                )

        return {
            "a": {
                "eval_id": res_a.eval_id,
                "name": res_a.subject.name,
                "kind": res_a.subject.kind,
                "step": res_a.subject.step,
                "suite": res_a.eval_config.suite,
                "source_path": item_a.source_path,
            },
            "b": {
                "eval_id": res_b.eval_id,
                "name": res_b.subject.name,
                "kind": res_b.subject.kind,
                "step": res_b.subject.step,
                "suite": res_b.eval_config.suite,
                "source_path": item_b.source_path,
            },
            "rows": rows,
        }

    def discover_checkpoints(
        self,
        directory: str | Path,
        glob_pattern: str = "step_*",
        run_id: str | None = None,
        suite: str | None = None,
        tokens_per_step: int | None = None,
    ) -> list[CheckpointCandidate]:
        self.refresh_if_changed()
        base = Path(directory).expanduser()
        if not base.exists() or not base.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {base}")

        existing_by_step: dict[int, str] = {}
        existing_by_path: dict[str, str] = {}
        with self._lock:
            for item in self._evals.values():
                r = item.result
                if suite and r.eval_config.suite != suite:
                    continue
                if run_id and r.subject.run_id == run_id and r.subject.step is not None:
                    existing_by_step[r.subject.step] = r.eval_id
                if r.subject.checkpoint_path:
                    existing_by_path[str(Path(r.subject.checkpoint_path).resolve())] = r.eval_id
                existing_by_path[str(Path(r.backend.model_ref))] = r.eval_id

        candidates: list[CheckpointCandidate] = []
        for match in sorted(base.glob(glob_pattern)):
            step = parse_step_from_name(match.name)
            resolved_str = str(match.resolve())
            existing_id = existing_by_path.get(resolved_str)
            if existing_id is None and step is not None:
                existing_id = existing_by_step.get(step)
            tokens = (step * tokens_per_step) if (step is not None and tokens_per_step) else None
            candidates.append(
                CheckpointCandidate(
                    path=resolved_str,
                    name=match.name,
                    step=step,
                    tokens_seen=tokens,
                    already_evaluated=existing_id is not None,
                    existing_eval_id=existing_id,
                )
            )

        candidates.sort(key=lambda c: (c.step is None, c.step or 0, c.name))
        return candidates

    def summary_stats(self) -> dict[str, Any]:
        self.refresh_if_changed()
        with self._lock:
            total = len(self._evals)
            pretrained = sum(
                1 for e in self._evals.values() if e.result.subject.kind == "pretrained"
            )
            checkpoints = total - pretrained
            formats: dict[str, int] = {}
            for e in self._evals.values():
                formats[e.source_format] = formats.get(e.source_format, 0) + 1
            return {
                "root_dir": str(self.root_dir),
                "results_dir": str(self.results_dir),
                "total_evals": total,
                "pretrained_evals": pretrained,
                "checkpoint_evals": checkpoints,
                "runs_count": len(self.get_runs()),
                "suites_count": len(self._suites),
                "formats": formats,
                "validation_issues": [i.model_dump() for i in self._issues],
            }
