"""Keep tests, including source guards in subprocesses, independent of caller Git state."""

import os

import pytest


@pytest.fixture(autouse=True)
def isolate_git_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A temporary cwd alone cannot override an inherited Git directory or index."""
    for key in tuple(os.environ):
        if key.upper().startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "0")
