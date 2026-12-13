from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pretrain_eval.schema import (
    BackendConfig,
    EvalConfigMeta,
    EvalResult,
    MetricValue,
    RunMeta,
    SubjectMeta,
)
from pretrain_eval.store import RepoStore, import_lm_eval_json, parse_step_from_name


def _make_result(
    eval_id: str,
    *,
    kind: str = "pretrained",
    name: str = "model-a",
    run_id: str | None = None,
    step: int | None = None,
    tokens_seen: int | None = None,
    num_params: int | None = 1_000_000_000,
    bpb: float = 0.75,
    hs: float = 0.60,
    suite: str = "pretrain_fast",
) -> EvalResult:
    return EvalResult(
        eval_id=eval_id,
        created_at=datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        subject=SubjectMeta(
            kind=kind,  # type: ignore[arg-type]
            name=name,
            run_id=run_id,
            step=step,
            tokens_seen=tokens_seen,
            num_params=num_params,
        ),
        backend=BackendConfig(type="hf_local", model_ref=f"org/{name}"),
        eval_config=EvalConfigMeta(suite=suite, tasks=["bpb/val_domains", "hellaswag"]),
        metrics={
            "bpb/val_domains": {
                "bpb": MetricValue(value=bpb, stderr=0.005, samples=100, higher_is_better=False)
            },
            "hellaswag": {
                "acc_norm": MetricValue(value=hs, stderr=0.01, samples=500, higher_is_better=True)
            },
        },
        tags=["test"],
    )


def test_multiformat_roundtrip_json_yaml_toml(tmp_path: Path) -> None:
    store = RepoStore(root_dir=tmp_path)
    r_json = _make_result("eval_json", name="Base-JSON", bpb=0.72, hs=0.64)
    r_yaml = _make_result("eval_yaml", name="Base-YAML", bpb=0.70, hs=0.66)
    r_toml = _make_result("eval_toml", name="Base-TOML", bpb=0.68, hs=0.68)

    p_json = store.save_result(r_json, fmt="json")
    p_yaml = store.save_result(r_yaml, fmt="yaml")
    p_toml = store.save_result(r_toml, fmt="toml")

    assert p_json.suffix == ".json"
    assert p_yaml.suffix == ".yaml"
    assert p_toml.suffix == ".toml"

    reloaded = RepoStore(root_dir=tmp_path)
    stats = reloaded.summary_stats()
    assert stats["total_evals"] == 3
    assert stats["formats"] == {"json": 1, "yaml": 1, "toml": 1}
    assert reloaded.get_issues() == []

    for eid, exp_bpb in [("eval_json", 0.72), ("eval_yaml", 0.70), ("eval_toml", 0.68)]:
        item = reloaded.get_eval(eid)
        assert item is not None
        mv = item.result.get_metric("bpb/val_domains", "bpb")
        assert mv is not None and mv.value == pytest.approx(exp_bpb)


def test_run_meta_inheritance_and_flops(tmp_path: Path) -> None:
    store = RepoStore(root_dir=tmp_path)
    store.save_run_meta(
        RunMeta(
            run_id="exp-1b",
            family="my-llm",
            num_params=1_000_000_000,
            active_params=500_000_000,
            tags=["moe", "v1"],
        ),
        fmt="yaml",
    )
    ckpt = _make_result(
        "ckpt_1000",
        kind="checkpoint",
        name="exp-1b@1k",
        run_id="exp-1b",
        step=1000,
        tokens_seen=10_000_000_000,
        num_params=None,
    )
    store.save_result(ckpt, fmt="json")

    loaded = store.get_eval("ckpt_1000")
    assert loaded is not None
    assert loaded.result.subject.family == "my-llm"
    assert loaded.result.subject.num_params == 1_000_000_000
    assert loaded.result.subject.active_params == 500_000_000
    assert loaded.result.subject.effective_flops() == pytest.approx(6.0 * 500_000_000 * 10_000_000_000)
    assert set(loaded.result.tags) >= {"moe", "v1", "test"}


def test_secret_rejected_in_backend_extra() -> None:
    with pytest.raises(ValueError, match="api_key_env"):
        BackendConfig(type="openai_compat", model_ref="m", extra={"api_key": "sk-secret"})


def test_curves_leaderboard_pareto_and_diff(tmp_path: Path) -> None:
    store = RepoStore(root_dir=tmp_path)
    store.save_result(_make_result("base_small", name="Small-0.5B", num_params=500_000_000, bpb=0.80, hs=0.55))
    store.save_result(_make_result("base_big", name="Big-3B", num_params=3_000_000_000, bpb=0.65, hs=0.74))
    store.save_result(
        _make_result(
            "run_s1",
            kind="checkpoint",
            name="run1@1k",
            run_id="run1",
            step=1000,
            tokens_seen=2_000_000_000,
            num_params=1_000_000_000,
            bpb=0.82,
            hs=0.50,
        )
    )
    store.save_result(
        _make_result(
            "run_s2",
            kind="checkpoint",
            name="run1@5k",
            run_id="run1",
            step=5000,
            tokens_seen=10_000_000_000,
            num_params=1_000_000_000,
            bpb=0.71,
            hs=0.66,
        )
    )

    curves = store.get_curves(metric_keys=["bpb/val_domains::bpb"], x_axis="tokens_seen")
    assert curves["higher_is_better"] is False
    assert len(curves["series"]) == 1
    assert [p["x"] for p in curves["series"][0]["points"]] == [2_000_000_000, 10_000_000_000]
    assert len(curves["baselines"]) == 2

    lb = store.get_leaderboard(run_mode="best", pareto_x="num_params", sort_by="hellaswag::acc_norm")
    names = [r["name"] for r in lb["rows"]]
    assert names == ["Big-3B", "run1@5k", "Small-0.5B"]
    assert all(r["is_pareto"] for r in lb["rows"])  # strictly rising with params

    diff = store.diff_results("run_s1", "run_s2")
    by_task = {row["task"]: row for row in diff["rows"]}
    # BPB dropped from 0.82 -> 0.71 => improved=True!
    assert by_task["bpb/val_domains"]["delta"] == pytest.approx(-0.11)
    assert by_task["bpb/val_domains"]["improved"] is True
    assert by_task["bpb/val_domains"]["significant"] is True
    # HellaSwag climbed from 0.50 -> 0.66 => improved=True!
    assert by_task["hellaswag"]["delta"] == pytest.approx(0.16)
    assert by_task["hellaswag"]["improved"] is True


def test_lm_eval_importer(tmp_path: Path) -> None:
    sample = {
        "results": {
            "hellaswag": {
                "alias": "hellaswag",
                "acc,none": 0.4812,
                "acc_stderr,none": 0.005,
                "acc_norm,none": 0.6311,
                "acc_norm_stderr,none": 0.0048,
            },
            "wikitext": {
                "bits_per_byte,none": 0.712,
                "word_perplexity,none": 11.4,
            },
        },
        "n-samples": {"hellaswag": {"original": 10042, "effective": 10042}},
        "config": {"model": "hf", "model_args": "pretrained=org/base-1b", "model_dtype": "torch.bfloat16"},
        "lm_eval_version": "0.4.5",
        "total_evaluation_time_seconds": "95.4",
    }
    raw_file = tmp_path / "lm_eval_out.json"
    raw_file.write_text(json.dumps(sample), encoding="utf-8")

    res = import_lm_eval_json(
        raw_file,
        subject=SubjectMeta(kind="pretrained", name="Base-1B", num_params=1_000_000_000),
    )
    assert res.get_metric("hellaswag", "acc_norm").value == pytest.approx(0.6311)  # type: ignore[union-attr]
    assert res.get_metric("hellaswag", "acc_norm").higher_is_better is True  # type: ignore[union-attr]
    assert res.get_metric("wikitext", "bits_per_byte").higher_is_better is False  # type: ignore[union-attr]
    assert res.get_metric("wikitext", "word_perplexity").higher_is_better is False  # type: ignore[union-attr]


def test_checkpoint_discovery_and_malformed_file_resilience(tmp_path: Path) -> None:
    assert parse_step_from_name("step_0005000") == 5000
    assert parse_step_from_name("checkpoint-12000") == 12000
    assert parse_step_from_name("iter_250") == 250

    ckpts_dir = tmp_path / "ckpts"
    (ckpts_dir / "step_0001000").mkdir(parents=True)
    (ckpts_dir / "step_0002000").mkdir(parents=True)

    store = RepoStore(root_dir=tmp_path)
    store.save_result(
        _make_result(
            "existing_1000",
            kind="checkpoint",
            name="r1@1k",
            run_id="r1",
            step=1000,
            suite="pretrain_fast",
        )
    )

    cands = store.discover_checkpoints(
        ckpts_dir, glob_pattern="step_*", run_id="r1", suite="pretrain_fast", tokens_per_step=1000
    )
    assert len(cands) == 2
    assert cands[0].step == 1000 and cands[0].already_evaluated is True
    assert cands[1].step == 2000 and cands[1].already_evaluated is False
    assert cands[1].tokens_seen == 2_000_000

    # Drop a broken JSON in results/ and verify store surfaces an issue without crashing
    bad = tmp_path / "results" / "broken.json"
    bad.write_text("{not valid json", encoding="utf-8")
    issues = store.get_issues()
    assert len(issues) == 1
    assert "broken.json" in issues[0].path
