"""Run the mutating fixtures under hostile inherited Git settings."""

import os
import subprocess
import sys
from pathlib import Path


def test_git_fixtures_cannot_redirect_writes(tmp_path: Path) -> None:
    # Use a disposable stand-in for the caller. A regression must never target the project.
    caller = tmp_path / "caller"
    caller.mkdir()

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=caller)

    git("init", "-b", "protected")
    git("config", "user.name", "Caller")
    git("config", "user.email", "caller@example.invalid")
    git("config", "extensions.worktreeConfig", "true")
    git("config", "--worktree", "core.worktree", str(caller))
    (caller / "tracked").write_bytes(b"initial")
    git("add", "tracked")
    git("commit", "-m", "caller")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    (caller / "tracked").write_bytes(b"staged")
    git("add", "tracked")
    metadata = caller / ".git"
    global_config = tmp_path / "global"
    global_config.write_bytes(b"[commit]\n    gpgSign = true\n")

    def snapshot() -> tuple[bytes, ...]:
        return (
            git("rev-parse", "HEAD"),
            git("symbolic-ref", "HEAD"),
            git("for-each-ref", "--format=%(refname) %(objectname)"),
            global_config.read_bytes(),
            *(
                (metadata / name).read_bytes()
                for name in ("HEAD", "index", "config", "config.worktree")
            ),
        )

    before = snapshot()
    env = dict(
        os.environ,
        GIT_DIR=str(metadata),
        GIT_WORK_TREE=str(caller),
        GIT_INDEX_FILE=str(metadata / "index"),
        GIT_CONFIG_GLOBAL=str(global_config),
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="commit.gpgsign",
        GIT_CONFIG_VALUE_0="true",
    )
    tests = Path(__file__).resolve().parent
    execution = tests / "test_m8_s2_execution_path.py"
    bootstrap = tests / "test_m8_s2_bootstrap_compatibility.py"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"{execution}::test_tracked_tree_changes_are_rejected_before_binding",
            f"{execution}::test_source_guards_reject_directory_symlinks",
            f"{bootstrap}::test_exact_generated_version_and_native_hash_policy",
        ],
        cwd=tests.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert snapshot() == before
    assert result.returncode == 0, result.stdout + result.stderr
