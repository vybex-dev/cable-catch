import ast
import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_sim_imports_only_numpy_and_stdlib():
    """Spec Part 2: sim/ must run in Pyodide."""
    allowed = sys.stdlib_module_names | {"numpy", "sim"}
    bad = []
    for path in (ROOT / "sim").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue
            bad += [f"{path.name}: {n}" for n in names if n.split(".")[0] not in allowed]
    assert not bad


@pytest.mark.parametrize(
    "module", ["numpy", "torch", "gymnasium", "stable_baselines3", "tensorboard"]
)
def test_dependency_imports(module):
    importlib.import_module(module)
