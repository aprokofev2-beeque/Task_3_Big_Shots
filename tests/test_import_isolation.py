"""Importing package modules must not configure process-wide state."""

from __future__ import annotations

import os
import subprocess
import sys


def test_package_imports_have_no_process_wide_side_effects() -> None:
    script = r"""
import contextlib
import importlib
import io
import logging
import numpy as np

root = logging.getLogger()
root_before = (
    root.level,
    tuple(root.handlers),
    tuple(root.filters),
    logging.root.manager.disable,
)
rng_before = np.random.get_state()
stdout = io.StringIO()
stderr = io.StringIO()

modules = (
    "interfero_relief",
    "interfero_relief.preprocess",
    "interfero_relief.metrics",
    "interfero_relief.io",
    "interfero_relief.plotting",
    "interfero_relief.cli",
)
with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
    for module in modules:
        importlib.import_module(module)

root_after = (
    root.level,
    tuple(root.handlers),
    tuple(root.filters),
    logging.root.manager.disable,
)
rng_after = np.random.get_state()

assert stdout.getvalue() == "", f"Unexpected stdout during import: {stdout.getvalue()!r}"
assert stderr.getvalue() == "", f"Unexpected stderr during import: {stderr.getvalue()!r}"
assert root_after == root_before, "Package imports changed root logger configuration"
assert rng_after[0] == rng_before[0]
assert np.array_equal(rng_after[1], rng_before[1]), "Package imports changed global NumPy RNG state"
assert rng_after[2:] == rng_before[2:]
"""
    environment = os.environ.copy()
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode == 0, (
        "Import isolation check failed.\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
