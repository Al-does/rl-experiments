# Starting a study

This fork owns the scientific question and the recipes that answer it.
Read [the recipe guide](experiments/AGENTS.md) and the relevant package guide
in the sibling harness. Begin with the smallest runnable condition.

## Check the environment

Use `./scripts/bootstrap_local.sh` for initial setup. For an existing checkout,
confirm which editable library the lock resolves before changing either repo.

```bash
uv run --locked python -c 'import harness; print(harness.__file__)'
uv run --locked pytest -q
uv run --locked rl-harness experiments.example_study.smoke.experiment \
  --runtime jax --hardware cpu --smoke --no-upload-artifacts
```

Replace the dotted path with your leaf. The library checkout supplies the
code even with a locked install. Record both Git revisions and the experiment
lock for a reproducible run. For earlier training stacks, follow the
[paired revision instructions](README.md#choose-a-harness-revision) in a separate checkout.

## When changing a recipe

- Define what changes between conditions, what stays fixed and how to score
  the comparison. Give each seed and condition a distinct run ID.
- Start with a local CPU smoke. Inspect the run manifest for the device, seed
  and actual steps. Check an invariant such as an exact baseline or a known
  transition before interpreting training returns.
- For long runs, save a midpoint and test `--resume-from` into a fresh run
  with the same seed and recipe. Compare the overlapping updates. Use
  model-only snapshots for probes and the full state for continuation.
- Keep local smoke output in ignored `.smoke/`. Commit compact findings under
  `results/` when requested. Keep checkpoints and raw logs under `artifacts/`.
