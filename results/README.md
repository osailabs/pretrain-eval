# Evaluation Results Directory

This directory is the git-tracked source of truth for all evaluation metrics.

- **Supported formats:** `.json` (default when written by `pretrain-eval`), `.yaml` / `.yml`, and `.toml`.
- **Layout:**
  - `results/baselines/<model-slug>/<date>_<suite>_<id>.json` — Already-pretrained base models (displayed as horizontal baseline overlays on training curves and in leaderboards).
  - `results/runs/<run-id>/run.yaml` — Optional shared run metadata (`family`, `num_params`, `active_params`, `tokenizer_id`, `tags`) inherited by checkpoint files in the same folder.
  - `results/runs/<run-id>/step_<step>_<suite>_<id>.json` — Per-checkpoint evaluation snapshots.

To preview the dashboard with sample trajectories and pretrained baselines before running your own evals:

```bash
uv run pretrain-eval serve --demo
```

To validate every file in `results/`:

```bash
uv run pretrain-eval validate
```
