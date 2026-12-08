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
ACCOUNT = "owner@example.test"
UNQUOTED_T4 = ["--gpu", "T4", "--allow-unquoted-t4", "--expected-account", ACCOUNT]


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
            stdout = controls.get("usage", USAGE)
            if ENDPOINT in active:
                stdout = stdout.replace("0.00/hr", "1.50/hr").replace(
                    "assignments: 1", "assignments: 2"
                )
        elif verb == "whoami":
            stdout = f"Auth provider: oauth2\nEmail:         {controls.get('account', ACCOUNT)}\n"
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
            controls["accelerator"] = args[3] if len(args) == 4 else "CPU"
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
            accelerator = controls["accelerator"]
            assert Path(args[3]).read_text().strip().endswith(f"write_receipt({accelerator!r})")
            if controls.get("timeout"):
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            if controls.get("exec_failure"):
                code = 1
            else:
                colab_probe.write_receipt(accelerator)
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

    def run(output, extra=(), **overrides):
        controls.update(overrides)
        result = colab_smoke.main(["--output", str(output), *extra])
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
    monkeypatch.setattr(
        colab_probe, "gpu_inventory", lambda: {"accelerator": "Tesla T4", "vram_mib": 15000}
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


@pytest.mark.parametrize(
    "args",
    [
        ["--gpu", "T4"],
        [*UNQUOTED_T4, "--confirmed-rate", "1.5"],
        ["--gpu", "L4", "--allow-unquoted-t4", "--expected-account", ACCOUNT],
        ["--gpu", "T4", "--allow-unquoted-t4"],
    ],
)
def test_invalid_rate_options_refuse_before_provider_calls(fake_cli, tmp_path, args):
    _, commands = fake_cli
    with pytest.raises(SystemExit) as error:
        colab_smoke.main(
            ["--output", str(tmp_path / "gpu"), "--cpu-evidence", str(tmp_path), *args]
        )
    assert error.value.code == 2
    assert not commands


@pytest.fixture
def cpu_evidence(tmp_path, fake_cli):
    run, commands = fake_cli
    evidence = tmp_path / "cpu"
    assert run(evidence)[0] == 0
    colab_probe.RECEIPT.unlink()  # The next allocation has a fresh remote filesystem.
    commands.clear()
    return ["--cpu-evidence", str(evidence)]


def test_unquoted_t4_records_unknown_advance_rate_and_live_usage(fake_cli, tmp_path, cpu_evidence):
    run, commands = fake_cli
    result, report = run(tmp_path / "gpu", [*UNQUOTED_T4, *cpu_evidence])
    assert result == 0
    assert report["account_verified"] is True
    assert report["backend_assignments_before"] == 1
    assert report["advance_rate_status"] == "unknown"
    assert report["confirmed_rate_per_hour"] is None
    assert report["five_minute_estimated_units"] is None
    assert report["usage_during"]["rate_per_hour"] == "1.50"
    assert report["teardown"] == "verified"
    assert commands[:3] == [("whoami",), ("usage",), ("sessions",)]
    assert [call for call in commands if call[0] == "new"] == [
        ("new", "-s", report["session"], "--gpu", "T4")
    ]


@pytest.mark.parametrize("failure", ["exec_failure", "interrupt_upload"])
def test_unquoted_t4_stops_exact_assignment_once_on_failure(
    fake_cli, tmp_path, cpu_evidence, failure
):
    run, commands = fake_cli
    result, report = run(tmp_path / "gpu", [*UNQUOTED_T4, *cpu_evidence], **{failure: True})
    assert result == 1
    assert report["teardown"] == "verified"
    assert sum(call[0] == "new" for call in commands) == 1
    assert commands[-3:] == [("stop", "-s", ENDPOINT), ("sessions",), ("usage",)]


@pytest.mark.parametrize(
    "blocker", [{"account": "other@example.test"}, {"usage": USAGE.replace("201.50", "0.00")}]
)
def test_unquoted_t4_verifies_account_and_balance(fake_cli, tmp_path, cpu_evidence, blocker):
    run, commands = fake_cli
    result, report = run(tmp_path / "gpu", [*UNQUOTED_T4, *cpu_evidence], **blocker)
    assert result == 1
    assert report["teardown"] == "not_allocated"
    assert not any(call[0] == "new" for call in commands)
    assert "other@example.test" not in json.dumps(report)
