"""The package as a library: public names, lazy import, documentation, version and the example."""
import ast
import subprocess
import sys
from pathlib import Path
import pytest
import gpcoin

ROOT = Path(gpcoin.__file__).parent


def test_public_names_exist_and_are_documented():
    for n in gpcoin.__all__: assert getattr(gpcoin, n) is not None
    with pytest.raises(AttributeError): gpcoin.not_a_name


def test_import_is_light_and_changes_no_settings():
    code = "import os, sys; e = dict(os.environ); import gpcoin; assert e == dict(os.environ) and 'numba' not in sys.modules and 'numpy' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT.parent)


def test_every_public_object_has_a_docstring():
    missing = []
    for f in ROOT.rglob("*.py"):
        if {"tests", "experiments", "logs", ".venv"} & set(f.relative_to(ROOT).parts): continue
        tree = ast.parse(f.read_text(encoding="utf-8")); todo = [(f.name, tree)]
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
                todo.append((n.name, n))
                if isinstance(n, ast.ClassDef): todo += [(f"{n.name}.{m.name}", m) for m in n.body if isinstance(m, ast.FunctionDef) and not m.name.startswith("_")
                                                         and not any(isinstance(d, ast.Attribute) and d.attr == "setter" for d in m.decorator_list)]
        missing += [f"{f.name}: {name}" for name, node in todo if not ast.get_docstring(node)]
    assert not missing, missing


def test_version_matches_the_distribution():
    text = (ROOT.parent / "pyproject.toml").read_text(encoding="utf-8"); assert f'version = "{gpcoin.__version__}"' in text


def test_example_runs():
    out = subprocess.run([sys.executable, str(ROOT.parent / "examples" / "gpcoin_quickstart.py")], check=True, capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(ROOT.parent)}).stdout
    assert "savings" in out


def test_notebook_runs():
    """Every code cell of the example notebook, in order, headless and with few simulated subjects."""
    import json, os
    cells = json.loads((ROOT.parent / "examples" / "gpcoin_examples.ipynb").read_text(encoding="utf-8"))["cells"]
    code = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    env = {**os.environ, "PYTHONPATH": str(ROOT.parent), "GPCOIN_EXAMPLES_FAST": "1", "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", env=env, cwd=ROOT.parent / "examples")
    assert out.returncode == 0, out.stderr[-2000:]
    assert "same evidence for the next trial: True" in out.stdout
