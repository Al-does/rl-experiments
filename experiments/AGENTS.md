# `experiments/` — complete scientific recipes

This repository is your composition root. It editable-depends on the shared
`rl-harness` library. Generic library packages must never import experiments.

## Layout

```text
experiments/study_name/
  shared.py                 # optional family helpers
  condition_name/
    experiment.py           # required: def run(context)
    results/                # compact, reviewable outputs
    artifacts/              # large/raw; gitignored
```

## Promotion

Configure library components first. If you need a reusable RL concept, implement
it in the sibling `rl-harness` checkout and open a PR there. Keep only small
adapters and idiosyncratic science here.

## JAX recipes

Use the smoke recipe as a small working example. Choose the environment,
model, objective, optimizer, budget and checkpoint schedule in the leaf.
Keep the rollout and gradient update on device. Let the harness manage
progress, persistence and resume at chunk boundaries.

Prototype a new task here with pure functions and explicit state. For HMMs
and transducers, reuse the shared simulator and supply probability data and
task rules. A new environment family can provide its own reset and step.
Promote useful domains with their tests. Established benchmarks can start
in the library.

Run `uv run --locked pytest -q` and smoke changed leaves with
`uv run --locked rl-harness experiments.example_study.smoke.experiment --smoke --hardware cpu`
using the relevant dotted path. On mixed installations pass `--runtime jax`.
