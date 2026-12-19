"""Train through the public entry point used by a new checkout."""

import json
import subprocess
import sys


def test_example_smoke_recipe(tmp_path):
    results = tmp_path / "results"
    subprocess.run(
        [
            sys.executable, "-m", "harness.cli",
            "experiments.example_study.smoke.experiment",
            "--smoke", "--hardware", "cpu", "--runtime", "jax",
            "--results-dir", str(results),
            "--artifacts-dir", str(tmp_path / "artifacts"),
        ],
        check=True,
    )
    manifest = json.loads((results / "run_manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["hardware"]["jax_backend"] == "cpu"
