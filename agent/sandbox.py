"""Isolated execution for the coding agent.

Each run gets its own git worktree (a real checkout on its own branch,
sharing the repo's object store) so the agent can read/write files and
run tests without touching the main working copy. Cleaned up on exit.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass


@dataclass
class TestResult:
    passed: bool
    output: str
    returncode: int


class PathEscapeError(Exception):
    pass


class Sandbox:
    def __init__(self, repo_path: str, python_bin: str = sys.executable):
        self.repo_path = os.path.abspath(repo_path)
        self.python_bin = python_bin
        self.worktree_dir: str | None = None
        self.branch_name: str | None = None

    def __enter__(self) -> "Sandbox":
        base = tempfile.mkdtemp(prefix="agent-worktree-")
        self.worktree_dir = base
        self.branch_name = f"agent-run-{uuid.uuid4().hex[:8]}"
        subprocess.run(
            ["git", "worktree", "add", "-b", self.branch_name, self.worktree_dir, "HEAD"],
            cwd=self.repo_path, check=True, capture_output=True, text=True,
        )
        return self

    def __exit__(self, *exc) -> None:
        subprocess.run(
            ["git", "worktree", "remove", "--force", self.worktree_dir],
            cwd=self.repo_path, check=False, capture_output=True, text=True,
        )
        subprocess.run(
            ["git", "branch", "-D", self.branch_name],
            cwd=self.repo_path, check=False, capture_output=True, text=True,
        )

    def _resolve(self, rel_path: str) -> str:
        full = os.path.realpath(os.path.join(self.worktree_dir, rel_path))
        root = os.path.realpath(self.worktree_dir)
        if full != root and not full.startswith(root + os.sep):
            raise PathEscapeError(f"path escapes sandbox: {rel_path}")
        return full

    def read_file(self, rel_path: str) -> str:
        with open(self._resolve(rel_path), encoding="utf-8") as f:
            return f.read()

    def write_file(self, rel_path: str, content: str) -> None:
        full = self._resolve(rel_path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)

    def list_files(self, exts: tuple[str, ...] = (".py",)) -> list[str]:
        out = []
        for dirpath, dirnames, filenames in os.walk(self.worktree_dir):
            dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", ".venv")]
            for name in filenames:
                if name.endswith(exts):
                    rel = os.path.relpath(os.path.join(dirpath, name), self.worktree_dir)
                    out.append(rel)
        return sorted(out)

    def run_tests(self, timeout: int = 30) -> TestResult:
        try:
            proc = subprocess.run(
                [self.python_bin, "-m", "pytest", "-q"],
                cwd=self.worktree_dir, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            return TestResult(passed=False, output=f"TIMEOUT after {timeout}s\n{e}", returncode=-1)
        return TestResult(passed=proc.returncode == 0, output=proc.stdout + proc.stderr, returncode=proc.returncode)

    def diff(self) -> str:
        proc = subprocess.run(["git", "diff"], cwd=self.worktree_dir, capture_output=True, text=True)
        return proc.stdout
