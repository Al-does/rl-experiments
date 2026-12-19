# rl-experiments

**Start here** if you are new to this stack.

This is a composition-first harness for reproducible RL research.

- The primary goal is rapid code contribution from coding agents, in a way that
  thoughtfully controls slop and affords human review. Package-level
  `AGENTS.md` files guide agents so they compose existing, tested functionality
  instead of polluting the codebase.
- The secondary goal is careful tracking of experimental results and
  reproducibility — down to commit and seed.

The starter uses JAX and Optax on CPU by default. Compose existing RL
components for fast experiment design and prototyping. Optional
[vast.ai](https://vast.ai) tooling is available if you have
an API key, for cheaper parallel GPU runs.

Under the hood there are two git repositories:

| Repo | Role |
|---|---|
| **This repo (`rl-experiments`)** | Your science: experiment recipes, findings, compact `results/` |
| [`rl-harness`](https://github.com/Al-does/RL-Harness) | Shared library: `harness/`, `learners/`, `losses/`, `envs/`, `analysis/`, `devops/` |

You fork this repo and keep working under the name `rl-experiments`. Bootstrap
clones `rl-harness` beside it automatically. You do not rename anything.

## Fork and set up

Requires [uv](https://docs.astral.sh/uv/) and Python **3.13**. The checked-in
`.python-version` selects that interpreter for uv (which downloads it if needed);
`requires-python = ">=3.13,<3.14"` keeps installation on the supported minor
version while allowing patch updates. Python selection is independent of the
JAX CPU/CUDA dependency selection.

1. **Fork** this repository on GitHub (your copy keeps the name
   `rl-experiments` — no rename).
2. Clone *your* fork:

   ```bash
   git clone https://github.com/<you>/rl-experiments.git
   cd rl-experiments
   ```

3. Bootstrap — clones [`rl-harness`](https://github.com/Al-does/RL-Harness)
   beside this repo if needed, then editable-installs it together with CPU JAX,
   Optax and the development tools:

   ```bash
   ./scripts/bootstrap_local.sh
   ```

   Layout after bootstrap:

   ```text
   parent/
     rl-harness/        # shared library (cloned by bootstrap)
     rl-experiments/    # your fork (science lives here)
   ```

4. Smoke-check JAX PPO on CPU:

   ```bash
   uv run --locked rl-harness experiments.example_study.smoke.experiment --smoke --hardware cpu
   ```

5. Replace `experiments/example_study/` with your own studies.

### Verify the setup

From this repo, with the sibling harness checkout in place:

```bash
uv sync --locked
uv run --locked python --version
uv run --locked pytest -q -m "not slow"
```

The interpreter should report Python 3.13.x. If you intentionally change
dependencies or update the sibling harness's dependency declarations, run
`uv lock` to regenerate `uv.lock`, then repeat the checks and smoke run above.
Commit the regenerated lockfile with the dependency changes.

### JAX: CPU by default, CUDA opt-in

Bootstrap, plain `uv sync`, and plain `uv run` include the `dev` and `jax`
dependency groups. The `jax` group pins JAX/JAXlib 0.11.1 and Optax 0.2.8,
matching the Python 3.13 stack used in `alex-rl-experiments`. No extra install
step is needed for CPU JAX. Check device discovery and execute a compiled
operation:

```bash
uv run --locked python - <<'PY'
import jax
import jax.numpy as jnp
import optax

print("JAX", jax.__version__, "Optax", optax.__version__, jax.devices())
print(jax.jit(lambda x: x @ x)(jnp.eye(2)).block_until_ready())
PY
```

On Linux NVIDIA GPU machines with a CUDA 13-compatible driver, select the
`jax-cuda` group. It includes the same JAX/Optax stack, the CUDA 13 plugin,
CUDA libraries and the harness storage extra for B2 checkpoint uploads.

```bash
uv sync --locked --group jax-cuda
uv run --locked --group jax-cuda python -c \
  'import jax; print(jax.devices()); assert jax.default_backend() == "gpu"'
```

Keep `--group jax-cuda` on subsequent `uv run` commands for GPU recipes.
CUDA dependencies are Linux-only; macOS and Windows keep CPU JAX. The current
harness Vast bootstrap selects `jax-cuda` automatically, so the starter now
provides the group it expects. Remote `--run` commands execute in that synced
environment on Vast. For RunPod, use the separate launch command below.

The default test suite exercises JIT compilation, automatic differentiation,
an Optax optimizer update, vectorized seeded sampling and the PPO smoke recipe.
For older RLlib recipes, depend on `rl-harness[legacy]` and regenerate the lock.
Use `--runtime jax` for JAX recipes in a mixed installation.

## Open both repos in one Cursor / VS Code window

Day-to-day you will edit science here and reusable code in `../rl-harness`.
Use a **multi-root workspace** so both appear in one window.

**Option A — workspace file (recommended)**

After bootstrap, from the parent directory that contains both folders:

```bash
# parent/
#   rl-harness/
#   rl-experiments/    # your fork
```

Create `rl-dev.code-workspace` next to them (this repo ships an example you can
copy up one level):

```bash
cp rl-experiments/rl-dev.code-workspace .
# edit paths if your folder names differ, then:
cursor rl-dev.code-workspace
# or: File → Open Workspace from File… → rl-dev.code-workspace
```

**Option B — add folder manually**

1. Open your `rl-experiments` fork in Cursor.
2. **File → Add Folder to Workspace…** and select the sibling `rl-harness`.
3. **File → Save Workspace As…** so you can reopen both later.

Either way you get two roots in the sidebar (experiments + library) without
juggling windows.

## Choose a harness revision

Use the sibling library's `main` or a feature branch for development. The
JAX starter uses the 0.2 series. To reproduce an earlier run, select both
commits from the run manifest. For example, to run the RLlib starter from
a clean checkout:

```bash
git switch --detach a2b5a9d
git -C ../rl-harness fetch origin --tags
git -C ../rl-harness switch --detach v0.1.0
uv sync --locked
```

Switch both repos back to your development branches and sync again to resume work.

## What to commit where (read this)

| Change | Where |
|---|---|
| Experiment recipes, findings, compact `results/` | **Your fork** — push there |
| Reusable library code (`harness/`, `learners/`, `losses/`, …) | [`rl-harness`](https://github.com/Al-does/RL-Harness) — branch + PR |
| Fixes to this starter itself (bootstrap, example smoke, docs) | Optional small PR back to **upstream** `rl-experiments` |

**Do not open science PRs back to upstream `rl-experiments`.** Your research
stays on your fork. Only optional starter/docs fixes belong upstream. Library
work always goes to `rl-harness` PRs.

A change that touches both science and the library needs **two** commits (one
per repo).

## Run an experiment

```bash
uv run rl-harness experiments.<study>.<condition>.experiment --smoke
```

Runtime flags include `--seed`, `--smoke`, `--resume-from`, and
`--hardware-profile`. Scientific hyperparameters live in the recipe, not the
CLI. Compact outputs go under `results/<run-id>/`; large/raw data under ignored
`artifacts/<run-id>/`.

## vast.ai (optional)

```bash
uv run --group devops python -m devops.vast.provision up -n 1 --dry-run
```

Boxes clone **your fork** (results push target) and `rl-harness` as siblings.
Run provisioning from your fork checkout; the clone URL comes from its `origin`.
Override with `--experiment-repo-url URL` (plus `--branch` outside a checkout).
The dry run prints clone and publication targets. Vast publishes compact results
to the launch branch (or `--results-branch`). Details:
[`rl-harness` vast README](https://github.com/Al-does/RL-Harness/blob/main/devops/vast/README.md).

## RunPod Pods (optional)

The sibling harness also supports on-demand, non-interruptible Community Cloud
Pods without SSH. Configure `RUNPOD_API_KEY` and `GH_TOKEN`, plus `B2_*` when
checkpoints must survive teardown. The pinned Pod image installs both
checkouts with `--no-deps`. Run the starter through the Pod's `uv` to install
the locked CUDA group and add the B2 client for artifact uploads.
Always exercise the dry run first:

```bash
uv run python -m devops.runpod.pods.provision up \
  --run "/root/.local/bin/uv run --locked --no-default-groups --group jax-cuda \
    rl-harness experiments.example_study.smoke.experiment --runtime jax \
    --hardware cuda4090 --upload-artifacts" \
  --forward-b2 --self-destruct --dry-run
```

See the
[`rl-harness` RunPod runbook](https://github.com/Al-does/RL-Harness/tree/main/devops/runpod/pods).

## More architecture detail

Once you are set up, the library docs are the deep reference:

- [`rl-harness` README](https://github.com/Al-does/RL-Harness)
- [Multi-repo workflow](https://github.com/Al-does/RL-Harness/blob/main/docs/multi_repo.md)
