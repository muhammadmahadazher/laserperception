"""The Colab bridge uses a fake CLI and runs the CPU receipt payload on a tiny fixture."""

import hashlib
import json
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.cloud import colab_probe, colab_smoke

ENDPOINT = "m-owned"
OTHER = "m-other"
USAGE = "Current balance: 201.50 compute units\nUsage rate: 0.00/hr\nActive assignments: 1\n"


@pytest.fixture
def fake_cli(monkeypatch, tmp_path):
    commands = []
    controls = {}
    active = {OTHER: "other-session"}
    monkeypatch.setattr(colab_probe, "FIXTURE", tmp_path / "remote-fixture")
    monkeypatch.setattr(colab_probe, "RECEIPT", tmp_path / "remote-receipt")

    def invoke(command, **kwargs):
        _, verb, *args = command
        commands.append((verb, *args))
        assert command[0] == "colab"
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert 0 < kwargs["timeout"] <= 90
        stdout, stderr, code = "", "", 0
        if verb == "usage":
            stdout = USAGE
        elif verb == "sessions":
            stdout = "\n".join(
                f"[{name}] {endpoint} | Hardware: CPU | Shape: Standard | Variant: DEFAULT"
                for endpoint, name in active.items()
            )
            if controls.get("unverified") and controls.get("stopped"):
                stdout = "[colab] No active sessions found on server."
                stderr = "Authentication failed"
        elif verb == "new":
            controls["name"] = args[1]
            active[ENDPOINT] = args[1]
            if controls.get("interrupt"):
                signal.raise_signal(signal.SIGTERM)
            if controls.get("unknown_allocation"):
                active[ENDPOINT] = "?"
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        elif verb == "upload":
            assert args[3] == colab_smoke.REMOTE_FIXTURE
            colab_probe.FIXTURE.write_bytes(Path(args[2]).read_bytes())
            if controls.get("interrupt_upload"):
                signal.raise_signal(signal.SIGTERM)
        elif verb == "exec":
            assert Path(args[3]).read_text().strip().endswith("write_receipt('CPU')")
            if controls.get("timeout"):
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            if controls.get("exec_failure"):
                code = 1
            else:
                colab_probe.write_receipt("CPU")
        elif verb == "download":
            assert args[2] == colab_smoke.REMOTE_RECEIPT
            receipt = colab_probe.RECEIPT.read_bytes()
            Path(args[3]).write_bytes(b"{}" if controls.get("invalid_receipt") else receipt)
        elif verb == "stop":
            assert args[1] in {ENDPOINT, controls.get("name")}
            controls["stopped"] = True
            if controls.get("stop_failure") or controls.get("unknown_allocation"):
                code = 1
                if controls.get("unknown_allocation"):
                    assert args[1] != ENDPOINT
            else:
                active.pop(ENDPOINT, None)
        else:
            pytest.fail(f"Unexpected CLI call {command!r}")
        return subprocess.CompletedProcess(command, code, stdout, stderr)

    def run(output, **overrides):
        controls.update(overrides)
        result = colab_smoke.main(["--output", str(output)])
        assert OTHER in active
        return result, json.loads((output / "report.json").read_bytes())

    monkeypatch.setattr(
        colab_smoke,
        "subprocess",
        SimpleNamespace(
            run=invoke,
            DEVNULL=subprocess.DEVNULL,
            TimeoutExpired=subprocess.TimeoutExpired,
        ),
    )
    return run, commands


def test_colab_cpu_round_trip(fake_cli, tmp_path):
    run, commands = fake_cli
    out = tmp_path / "evidence"
    result, report = run(out)
    assert result == 0
    assert report["teardown"] == "verified"
    assert report["endpoint"] == ENDPOINT
    assert report["usage_after"]["balance"] == "201.50"
    receipt = (out / "receipt.json").read_bytes()
    assert report["receipt_sha256"] == hashlib.sha256(receipt).hexdigest()
    assert json.loads(receipt)["fixture_sha256"] == hashlib.sha256(colab_smoke.FIXTURE).hexdigest()
    assert [command[0] for command in commands] == [
        "usage",
        "sessions",
        "new",
        "sessions",
        "upload",
        "exec",
        "download",
        "stop",
        "sessions",
        "usage",
    ]


@pytest.mark.parametrize(
    "failure", ["exec_failure", "timeout", "interrupt", "interrupt_upload", "invalid_receipt"]
)
def test_job_failure_still_releases_runtime(fake_cli, tmp_path, failure):
    run, commands = fake_cli
    result, report = run(tmp_path / "evidence", **{failure: True})
    assert result == 1
    assert report["teardown"] == "verified"
    assert report["receipt_sha256"] is None
    assert ("stop", "-s", ENDPOINT) in commands
    if failure == "interrupt":
        assert not any(command[0] == "upload" for command in commands)
    if failure == "interrupt_upload":
        assert not any(command[0] == "exec" for command in commands)


@pytest.mark.parametrize("failure", ["stop_failure", "unverified", "unknown_allocation"])
def test_unverified_teardown_fails_and_reports_cleanup(fake_cli, tmp_path, capsys, failure):
    run, _ = fake_cli
    result, report = run(tmp_path / "evidence", **{failure: True})
    assert result == 1
    assert report["teardown"] == "unverified"
    message = capsys.readouterr().err
    assert report["session"] in message
    assert f"colab stop -s {report['endpoint'] or report['session']}" in message
    assert "Disconnect and delete runtime" in message


def test_gpu_preflight_refuses_missing_cpu_evidence(fake_cli, tmp_path):
    _, commands = fake_cli
    result = colab_smoke.main(
        [
            "--output",
            str(tmp_path / "gpu"),
            "--gpu",
            "T4",
            "--confirmed-rate",
            "1.5",
            "--cpu-evidence",
            str(tmp_path / "missing"),
        ]
    )
    assert result == 1
    assert [command[0] for command in commands] == ["usage", "sessions"]
