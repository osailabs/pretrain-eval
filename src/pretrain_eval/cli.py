from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Literal

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from pretrain_eval.backends.registry import probe_backend
from pretrain_eval.runners.executor import execute_eval_job
from pretrain_eval.schema import (
    BackendConfig,
    JobRequest,
    OutputFormat,
    SubjectMeta,
)
from pretrain_eval.store import RepoStore, import_lm_eval_json

app = typer.Typer(
    name="pretrain-eval",
    help="Git-native evaluation suite and local graphing webserver for model pretraining & base models.",
    no_args_is_help=True,
)
console = Console()


def _resolve_results_dir(root_dir: Path, results_dir: Path | None, demo: bool) -> Path | None:
    if results_dir is not None:
        return results_dir
    if demo:
        return root_dir / "examples" / "demo_results"
    return None


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Host interface to bind."),
    port: int = typer.Option(8000, help="Port for the local webserver."),
    root_dir: Path = typer.Option(Path("."), help="Repository root containing results/ and configs/."),
    results_dir: Path | None = typer.Option(None, help="Override path to results directory."),
    demo: bool = typer.Option(
        False,
        "--demo",
        help="Serve using examples/demo_results so you can preview graphs immediately.",
    ),
    open_browser: bool = typer.Option(False, "--open", help="Open dashboard URL in browser."),
    max_local_jobs: int = typer.Option(1, help="Max concurrent local GPU eval subprocesses."),
    max_remote_jobs: int = typer.Option(4, help="Max concurrent remote/API eval subprocesses."),
) -> None:
    """Launch the local Python evaluation webserver & interactive dashboard."""
    from pretrain_eval.web import create_app

    root = root_dir.resolve()
    res_dir = _resolve_results_dir(root, results_dir, demo)
    web_app = create_app(
        root_dir=root,
        results_dir=res_dir,
        max_local_jobs=max_local_jobs,
        max_remote_jobs=max_remote_jobs,
    )
    url = f"http://{host}:{port}"
    console.print(f"[bold cyan]pretrain-eval[/bold cyan] serving at [link={url}]{url}[/link]")
    console.print(f"  Results dir: [green]{web_app.state.store.results_dir}[/green]")
    if open_browser:
        webbrowser.open(url)
    uvicorn.run(web_app, host=host, port=port, log_level="info")


@app.command()
def run(
    model: str = typer.Option(..., "--model", "-m", help="Model repo ID, checkpoint path, or API model ID."),
    suite: str = typer.Option("bpb_domains", "--suite", "-s", help="Suite name from configs/suites/."),
    name: str | None = typer.Option(None, "--name", help="Display name for the model or checkpoint."),
    kind: Literal["pretrained", "checkpoint"] = typer.Option("pretrained", help="Subject kind."),
    run_id: str | None = typer.Option(None, help="Training run ID (for kind=checkpoint)."),
    step: int | None = typer.Option(None, help="Training step number."),
    tokens_seen: int | None = typer.Option(None, help="Total training tokens seen."),
    num_params: int | None = typer.Option(None, help="Total parameter count."),
    backend_type: Literal["hf_local", "openai_compat", "custom_ckpt", "mock"] = typer.Option(
        "hf_local", "--backend", "-b", help="Backend type."
    ),
    base_url: str | None = typer.Option(None, help="OpenAI-compatible base URL (for vLLM/SGLang/APIs)."),
    api_key_env: str | None = typer.Option(None, help="Env var holding API key (e.g. TOGETHER_API_KEY)."),
    dtype: str | None = typer.Option("bfloat16", help="Torch dtype for local HF backend."),
    device: str | None = typer.Option(None, help="Device (e.g. cuda:0, cpu, auto)."),
    limit: int | None = typer.Option(None, help="Max examples per task (for fast smoke evals)."),
    num_fewshot: int | None = typer.Option(None, help="Few-shot count override for lm-eval tasks."),
    fmt: OutputFormat = typer.Option("json", "--format", "-f", help="Result output format (json/yaml/toml)."),
    tag: list[str] = typer.Option([], "--tag", "-t", help="Tag(s) to attach to the result."),
    root_dir: Path = typer.Option(Path("."), help="Repository root."),
    results_dir: Path | None = typer.Option(None, help="Override results directory."),
) -> None:
    """Run an evaluation directly from the CLI and commit canonical stats to results/."""
    store = RepoStore(root_dir=root_dir, results_dir=results_dir)
    display_name = name or (f"{run_id}@step-{step}" if kind == "checkpoint" and run_id and step is not None else Path(model).name)
    req = JobRequest(
        subject=SubjectMeta(
            kind=kind,
            name=display_name,
            run_id=run_id,
            step=step,
            tokens_seen=tokens_seen,
            num_params=num_params,
            checkpoint_path=model if kind == "checkpoint" else None,
        ),
        backend=BackendConfig(
            type=backend_type,
            model_ref=model,
            base_url=base_url,
            api_key_env=api_key_env,
            dtype=dtype if backend_type == "hf_local" else None,
            device=device,
        ),
        suite=suite,
        limit=limit,
        num_fewshot=num_fewshot,
        output_format=fmt,
        tags=list(tag),
    )

    def _on_event(ev: dict) -> None:
        if ev.get("type") == "log":
            console.print(f"[dim]{ev.get('message')}[/dim]")

    result, saved_path = execute_eval_job(req, store, event_cb=_on_event)
    console.print(f"[bold green]Saved:[/bold green] {saved_path}")
    table = Table(title=f"Results: {result.subject.name}")
    table.add_column("Task")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_column("StdErr", justify="right")
    for task, m_map in sorted(result.metrics.items()):
        for m_name, mv in sorted(m_map.items()):
            table.add_row(
                task,
                m_name,
                f"{mv.value:.4f}",
                f"± {mv.stderr:.4f}" if mv.stderr is not None else "-",
            )
    console.print(table)


@app.command()
def sweep(
    directory: Path = typer.Argument(..., help="Directory containing training checkpoints."),
    run_id: str = typer.Option(..., "--run-id", help="Training run identifier."),
    suite: str = typer.Option("pretrain_fast", "--suite", "-s", help="Suite name from configs/suites/."),
    glob_pattern: str = typer.Option("step_*", "--glob", help="Glob pattern matching checkpoints."),
    backend_type: Literal["hf_local", "custom_ckpt", "mock"] = typer.Option("hf_local", "--backend"),
    tokens_per_step: int | None = typer.Option(None, help="Tokens per step to auto-compute tokens_seen."),
    num_params: int | None = typer.Option(None, help="Model parameter count."),
    limit: int | None = typer.Option(None, help="Optional per-task sample limit."),
    fmt: OutputFormat = typer.Option("json", "--format", "-f"),
    skip_existing: bool = typer.Option(True, help="Skip checkpoints already evaluated in results/."),
    root_dir: Path = typer.Option(Path("."), help="Repository root."),
    results_dir: Path | None = typer.Option(None, help="Override results directory."),
) -> None:
    """Evaluate all pending checkpoints in a directory and save results to results/."""
    store = RepoStore(root_dir=root_dir, results_dir=results_dir)
    candidates = store.discover_checkpoints(
        directory=directory,
        glob_pattern=glob_pattern,
        run_id=run_id,
        suite=suite,
        tokens_per_step=tokens_per_step,
    )
    if not candidates:
        console.print(f"[yellow]No checkpoints matching '{glob_pattern}' found in {directory}[/yellow]")
        raise typer.Exit(code=1)

    for cand in candidates:
        if skip_existing and cand.already_evaluated:
            console.print(f"[dim]Skipping already-evaluated checkpoint: {cand.name} ({cand.existing_eval_id})[/dim]")
            continue
        console.print(f"[bold cyan]Evaluating[/bold cyan] {cand.name} (step={cand.step})...")
        req = JobRequest(
            subject=SubjectMeta(
                kind="checkpoint",
                name=f"{run_id}@{cand.name}",
                run_id=run_id,
                step=cand.step,
                tokens_seen=cand.tokens_seen,
                num_params=num_params,
                checkpoint_path=cand.path,
            ),
            backend=BackendConfig(type=backend_type, model_ref=cand.path),
            suite=suite,
            limit=limit,
            output_format=fmt,
        )
        _, out_path = execute_eval_job(req, store)
        console.print(f"  [green]Saved:[/green] {out_path}")


@app.command("import-lm-eval")
def import_lm_eval(
    file: Path = typer.Argument(..., help="Path to an EleutherAI lm-evaluation-harness results JSON."),
    name: str = typer.Option(..., "--name", help="Display name for this model or checkpoint."),
    kind: Literal["pretrained", "checkpoint"] = typer.Option("pretrained"),
    family: str | None = typer.Option(None),
    run_id: str | None = typer.Option(None),
    step: int | None = typer.Option(None),
    tokens_seen: int | None = typer.Option(None),
    num_params: int | None = typer.Option(None),
    suite: str | None = typer.Option(None),
    fmt: OutputFormat = typer.Option("json", "--format", "-f"),
    tag: list[str] = typer.Option([], "--tag", "-t"),
    root_dir: Path = typer.Option(Path("."), help="Repository root."),
    results_dir: Path | None = typer.Option(None, help="Override results directory."),
) -> None:
    """Import an existing lm-evaluation-harness JSON into the repo results/ directory."""
    store = RepoStore(root_dir=root_dir, results_dir=results_dir)
    subj = SubjectMeta(
        kind=kind,
        name=name,
        family=family,
        run_id=run_id,
        step=step,
        tokens_seen=tokens_seen,
        num_params=num_params,
    )
    result = import_lm_eval_json(file, subject=subj, suite=suite, tags=list(tag) or None)
    saved = store.save_result(result, fmt=fmt)
    console.print(f"[bold green]Imported {len(result.metrics)} tasks to:[/bold green] {saved}")


@app.command()
def validate(
    root_dir: Path = typer.Option(Path("."), help="Repository root."),
    results_dir: Path | None = typer.Option(None, help="Override results directory."),
    demo: bool = typer.Option(False, "--demo", help="Validate examples/demo_results."),
) -> None:
    """Validate all JSON/YAML/TOML result and config files in the repository (CI-friendly)."""
    root = root_dir.resolve()
    store = RepoStore(root_dir=root, results_dir=_resolve_results_dir(root, results_dir, demo))
    stats = store.summary_stats()
    issues = store.get_issues()

    console.print(
        f"Indexed [bold]{stats['total_evals']}[/bold] evals "
        f"({stats['pretrained_evals']} pretrained, {stats['checkpoint_evals']} checkpoints) "
        f"across {stats['runs_count']} run(s) and {stats['suites_count']} suite(s). "
        f"Formats: {stats['formats']}"
    )
    if issues:
        console.print(f"[bold red]Found {len(issues)} validation error(s):[/bold red]")
        for issue in issues:
            console.print(f"  [red]✗[/red] {issue.path}: {issue.error}")
        raise typer.Exit(code=1)
    console.print("[bold green]All result and config files are valid.[/bold green]")


@app.command()
def probe(
    model: str = typer.Option("", "--model", "-m"),
    backend_type: Literal["hf_local", "openai_compat", "custom_ckpt", "mock"] = typer.Option(
        "openai_compat", "--backend", "-b"
    ),
    base_url: str | None = typer.Option("http://127.0.0.1:8001/v1"),
    api_key_env: str | None = typer.Option(None),
) -> None:
    """Probe a backend/endpoint for reachability and prompt-logprob (BPB/cloze) support."""
    cfg = BackendConfig(
        type=backend_type,
        model_ref=model,
        base_url=base_url if backend_type == "openai_compat" else None,
        api_key_env=api_key_env,
    )
    res = probe_backend(cfg)
    status = "[bold green]OK[/bold green]" if res.ok else "[bold red]FAILED[/bold red]"
    console.print(f"Status: {status}  Latency: {res.latency_ms} ms")
    console.print(f"  Generate:        {res.capabilities.supports_generate}")
    console.print(f"  Prompt Logprobs: {res.capabilities.supports_prompt_logprobs}")
    if res.capabilities.available_models:
        console.print(f"  Models ({len(res.capabilities.available_models)}): {', '.join(res.capabilities.available_models[:8])}")
    if res.capabilities.notes:
        console.print(f"  Notes: {res.capabilities.notes}")
    if res.error:
        console.print(f"  [red]Error: {res.error}[/red]")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
