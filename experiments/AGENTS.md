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

## Choosing components

- Use `make_ppo` or discrete `make_sac` from `learners.jax`. Pass a learner's
  `init`, `update` and `env_steps_per_update` into `harness.jax_runner.run_jax`.
  Include task, model, optimizer and objective settings in checkpoint metadata.
- For synchronized fixed episodes, set `collection="episodes"` and match
  `num_steps` to the horizon. A GRU needs complete episodes. For early resets
  or continuing tasks, use streaming with bounded history. Set collection on
  `PPOConfig` for PPO and on `make_sac` for SAC.
- Add training-only predictions via `auxiliary=`. Align targets and boolean
  masks with the actions. Keep privileged labels out of observations.
  Check that disabling the term reproduces the baseline.

Keep related variants in thin leaves that call a study-local Python helper.
Use [the root checks](../AGENTS.md) with each changed leaf.
