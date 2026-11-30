#!/usr/bin/env python3
"""
Pre-commit check: unit tests + unused-import lint. Exits non-zero on any problem.

    python scripts/check.py

Run it before every commit (or install it as .git/hooks/pre-commit).
"""

import ast
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINTED = ["main.py", "config", "core", "services", "providers/llm", "tests"]


def unused_imports(path: pathlib.Path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported[(alias.asname or alias.name).split(".")[0]] = node.lineno
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported[alias.asname or alias.name] = node.lineno
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    lines = source.splitlines()
    return [(line, name) for name, line in imported.items()
            if name not in used and "noqa" not in lines[line - 1]]


def lint() -> int:
    problems = 0
    for target in LINTED:
        p = ROOT / target
        for file in ([p] if p.is_file() else sorted(p.rglob("*.py"))):
            for line, name in unused_imports(file):
                print(f"{file.relative_to(ROOT)}:{line}: unused import '{name}'")
                problems += 1
    return problems


def main() -> int:
    print("== lint")
    problems = lint()
    print("ok" if not problems else f"{problems} problem(s)")
    print("== tests")
    tests = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=ROOT)
    return 1 if problems or tests.returncode else 0


if __name__ == "__main__":
    sys.exit(main())
