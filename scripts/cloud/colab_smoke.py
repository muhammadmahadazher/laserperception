"""Run a bounded Colab setup smoke and verify its named backend assignment is gone."""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

FIXTURE = b"LaserPerception Colab setup fixture v1\n"
REMOTE_FIXTURE = "/content/laserperception-fixture.txt"
REMOTE_RECEIPT = "/content/laserperception-receipt.json"
REPORT_SCHEMA = "laserperception.colab.smoke.v1"
SESSION_ROW = re.compile(
    r"\[([a-zA-Z0-9_.?-]+)\] ([a-zA-Z0-9_.-]+) \| Hardware: [^|]+"
    r" \| Shape: [^|]+ \| Variant: [a-zA-Z0-9_-]+"
)
GPU_LIMIT = 300
CLEANUP_RESERVE = 75


class SmokeError(RuntimeError):
    """A safe diagnostic that excludes raw provider output."""


def cli(*args: str, deadline: float, limit: int = 25) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SmokeError(f"Deadline reached before colab {args[0]}")
    try:
        result = subprocess.run(
            ["colab", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=min(limit, remaining),
            start_new_session=True,
            env={
                **os.environ,
                "COLAB_CLI_REQUEST_TIMEOUT": "15",
                "NO_COLOR": "1",
            },
        )
    except subprocess.TimeoutExpired:
        raise SmokeError(f"colab {args[0]} timed out") from None
    except OSError:
        raise SmokeError("Could not start the official colab command") from None
    if result.returncode:
        raise SmokeError(f"colab {args[0]} exited {result.returncode}")
    # With an empty local store, the CLI can print an empty list after failed auth.
    if args[0] == "sessions" and result.stderr.strip():
        raise SmokeError("colab sessions reported a diagnostic; backend state is unverified")
    return result.stdout


def sessions(deadline: float) -> dict[str, str]:
    assignments = {}
    lines = [
        line
        for line in cli("sessions", deadline=deadline).splitlines()
        if line.strip()
        and not re.fullmatch(r"\[colab\] Pruned \d+ stale local session\(s\)\.", line)
    ]
    if lines == ["[colab] No active sessions found on server."]:
        return {}
    for line in lines:
        match = SESSION_ROW.fullmatch(line)
        if match is None:
            raise SmokeError("Unrecognized colab sessions output")
        name, endpoint = match.groups()
        assignments[endpoint] = name
    if not assignments:
        raise SmokeError("Missing backend assignment list")
    return assignments


def usage(deadline: float) -> dict | None:
    try:
        output = cli("usage", deadline=deadline)
    except SmokeError:
        return None
    match = re.fullmatch(
        r"Current balance: (\d+\.\d+) compute units\n"
        r"Usage rate: (\d+\.\d+)/hr\nActive assignments: (\d+)",
        output.strip(),
    )
    if match is None:
        return None
    balance, rate, count = match.groups()
    return {"balance": balance, "rate_per_hour": rate, "active_assignments": int(count)}


def endpoint_for(assignments: dict[str, str], name: str) -> str | None:
    matches = [eid for eid, label in assignments.items() if label == name]
    if len(matches) > 1:
        raise SmokeError(f"Multiple backend assignments for {name}")
    return next(iter(matches), None)


def stop_verified(report: dict, deadline: float, existing: dict[str, str]) -> None:
    name = report["session"]
    for _ in range(2):
        if report["endpoint"] is None:
            try:
                endpoint = endpoint_for(sessions(deadline), name)
                if endpoint in existing:
                    report["cleanup_errors"].append("Task name resolved to a pre-existing runtime")
                    break
                report["endpoint"] = endpoint
            except SmokeError as error:
                report["cleanup_errors"].append(str(error))
        target = report["endpoint"] or name
        try:
            cli("stop", "-s", target, deadline=deadline, limit=20)
            stopped = True
        except SmokeError as error:
            report["cleanup_errors"].append(str(error))
            stopped = False
        try:
            active = sessions(deadline)
        except SmokeError as error:
            report["cleanup_errors"].append(str(error))
            continue
        if target not in active and name not in active.values() and (report["endpoint"] or stopped):
            report["teardown"] = "verified"
            return
    target = report["endpoint"] or name
    print(
        f"TEARDOWN UNVERIFIED for {name}. Run: colab stop -s {target}; colab sessions. "
        "In the Colab UI, use Runtime > Disconnect and delete runtime for the matching session.",
        file=sys.stderr,
        flush=True,
    )


def validate_receipt(path: Path, accelerator: str) -> None:
    try:
        if not 0 < path.stat().st_size <= 8192:
            raise ValueError
        data = json.loads(path.read_bytes())
        if (
            data["schema"] != "laserperception.colab.probe.v1"
            or data["fixture_sha256"] != hashlib.sha256(FIXTURE).hexdigest()
            or data["fixture_size"] != len(FIXTURE)
            or data["requested_accelerator"] != accelerator
            or not isinstance(data["python"], str)
            or not data["python"]
        ):
            raise ValueError
        gpu = data["gpu"]
        if accelerator == "CPU":
            if gpu is not None:
                raise ValueError
        elif not re.search(rf"\b{accelerator}\b", gpu["accelerator"]) or gpu["vram_mib"] <= 0:
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise SmokeError(
            "Remote receipt failed validation (fixture hash or runtime identity)"
        ) from None


def run_probe(
    name: str,
    accelerator: str,
    output: Path,
    deadline: float,
    interrupted: Callable[[], bool],
) -> None:
    with TemporaryDirectory(prefix="lp-colab-") as scratch:
        root = Path(scratch)
        fixture = root / "fixture.txt"
        fixture.write_bytes(FIXTURE)
        probe = root / "probe.py"
        source = Path(__file__).with_name("colab_probe.py").read_text(encoding="utf-8")
        probe.write_text(f"{source}\nwrite_receipt({accelerator!r})\n", encoding="utf-8")
        receipt = root / "receipt.json"
        cli("upload", "-s", name, str(fixture), REMOTE_FIXTURE, deadline=deadline)
        if interrupted():
            raise SmokeError("Interrupted after fixture upload")
        cli("exec", "-s", name, "-f", str(probe), deadline=deadline, limit=60)
        if interrupted():
            raise SmokeError("Interrupted after remote execution")
        cli("download", "-s", name, REMOTE_RECEIPT, str(receipt), deadline=deadline)
        validate_receipt(receipt, accelerator)
        (output / "receipt.json").write_bytes(receipt.read_bytes())


def verify_account(expected: str, deadline: float) -> None:
    output = cli("whoami", deadline=deadline)
    emails = re.findall(r"^Email:[ \t]+(\S+)[ \t]*$", output, re.MULTILINE)
    if [email.casefold() for email in emails] != [expected.casefold()]:
        raise SmokeError("Authenticated Colab identity did not match the intended account")


def gpu_preflight(rate: Decimal | None, cpu_evidence: Path, before: dict | None) -> None:
    try:
        cpu_report = json.loads((cpu_evidence / "report.json").read_bytes())
        receipt = cpu_evidence / "receipt.json"
        validate_receipt(receipt, "CPU")
        if (
            cpu_report["schema"] != REPORT_SCHEMA
            or cpu_report["accelerator"] != "CPU"
            or cpu_report["teardown"] != "verified"
            or not cpu_report["endpoint"]
            or cpu_report["outcome"] != "passed"
            or cpu_report["receipt_sha256"] != hashlib.sha256(receipt.read_bytes()).hexdigest()
        ):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, SmokeError):
        raise SmokeError(
            "GPU smoke requires a successful CPU receipt and verified teardown"
        ) from None
    if before is None:
        raise SmokeError("GPU smoke requires a verified account usage reading")
    balance = Decimal(before["balance"])
    if rate is None and balance <= 0:
        raise SmokeError("An unquoted T4 probe requires a positive compute-unit balance")
    if rate is not None and balance < rate / 12:
        raise SmokeError("Insufficient balance for five minutes at the confirmed rate")


def smoke(args: argparse.Namespace, interrupted: Callable[[], bool]) -> int:
    accelerator = args.gpu or "CPU"
    name = f"lp-smoke-{uuid4().hex[:12]}"
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": REPORT_SCHEMA,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "session": name,
        "endpoint": None,
        "accelerator": accelerator,
        "teardown": "not_allocated",
        "outcome": "failed",
        "cleanup_errors": [],
        "usage_before": None,
        "usage_after": None,
        "receipt_sha256": None,
    }
    try:
        preflight = time.monotonic() + 45
        if args.allow_unquoted_t4:
            report["advance_rate_status"] = "unknown"
            report["confirmed_rate_per_hour"] = None
            report["five_minute_estimated_units"] = None
            report["usage_during"] = None
        if args.expected_account:
            verify_account(args.expected_account, preflight)
            report["account_verified"] = True
        report["usage_before"] = usage(preflight)
        active = sessions(preflight)
        if args.allow_unquoted_t4:
            report["backend_assignments_before"] = len(active)
        if name in active.values():
            raise SmokeError(f"Session name already active: {name}")
        gpu_args = []
        if args.gpu:
            gpu_preflight(args.confirmed_rate, args.cpu_evidence, report["usage_before"])
            gpu_args = ["--gpu", args.gpu]
            if args.confirmed_rate is not None:
                report["confirmed_rate_per_hour"] = str(args.confirmed_rate)
                report["five_minute_estimated_units"] = str(args.confirmed_rate / 12)
        if interrupted():
            raise SmokeError("Interrupted before allocation")
        print(f"Starting {name}. Cleanup: colab stop -s {name}", flush=True)
        start = time.monotonic()
        deadline = start + GPU_LIMIT
        job_deadline = deadline - CLEANUP_RESERVE
        report["teardown"] = "unverified"
        try:
            cli("new", "-s", name, *gpu_args, deadline=job_deadline, limit=90)
            report["endpoint"] = endpoint_for(sessions(job_deadline), name)
            if report["endpoint"] is None or report["endpoint"] in active:
                report["endpoint"] = None
                raise SmokeError("Could not establish a fresh backend assignment")
            print(f"{name} backend assignment {report['endpoint']}", flush=True)
            if interrupted():
                raise SmokeError("Interrupted after allocation")
            if args.allow_unquoted_t4:
                report["usage_during"] = usage(min(job_deadline, time.monotonic() + 12))
                if interrupted():
                    raise SmokeError("Interrupted during usage check")
            run_probe(name, accelerator, args.output, job_deadline, interrupted)
            report["receipt_sha256"] = hashlib.sha256(
                (args.output / "receipt.json").read_bytes()
            ).hexdigest()
        finally:
            stop_verified(report, deadline, active)
            report["allocation_to_cleanup_seconds"] = round(time.monotonic() - start, 2)
        if interrupted():
            raise SmokeError("Interrupted during smoke")
        if report["teardown"] == "verified":
            report["outcome"] = "passed"
    except SmokeError as error:
        report["error"] = str(error)
        print(error, file=sys.stderr, flush=True)
    finally:
        if report["teardown"] == "verified":
            report["usage_after"] = usage(time.monotonic() + 20)
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"{name} teardown {report['teardown']}. Evidence: {args.output}", flush=True)
    return int(report["outcome"] != "passed")


def nonnegative_rate(value: str) -> Decimal:
    try:
        rate = Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("Expected a numeric compute-unit rate") from error
    if not rate.is_finite() or rate < 0:
        raise argparse.ArgumentTypeError("Expected a finite nonnegative compute-unit rate")
    return rate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New local evidence directory")
    parser.add_argument("--gpu", choices=("T4", "L4", "G4", "A100", "H100"))
    parser.add_argument(
        "--cpu-evidence", type=Path, help="Evidence directory from a successful CPU smoke"
    )
    rates = parser.add_mutually_exclusive_group()
    rates.add_argument(
        "--confirmed-rate", type=nonnegative_rate, help="Account-confirmed GPU CU/hour"
    )
    rates.add_argument(
        "--allow-unquoted-t4", action="store_true", help="Permit one T4 probe without a rate quote"
    )
    parser.add_argument(
        "--expected-account", help="Google account email expected from colab whoami"
    )
    args = parser.parse_args(argv)
    if args.allow_unquoted_t4 and (args.gpu != "T4" or not args.expected_account):
        parser.error("--allow-unquoted-t4 requires --gpu T4 and --expected-account")
    if args.gpu and args.cpu_evidence is None:
        parser.error("--gpu requires --cpu-evidence")
    if args.gpu and args.confirmed_rate is None and not args.allow_unquoted_t4:
        parser.error("--gpu requires --confirmed-rate or explicit --allow-unquoted-t4")

    interrupted = False

    def request_stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    handled = (signal.SIGINT, signal.SIGTERM)
    if hasattr(signal, "SIGHUP"):
        handled += (signal.SIGHUP,)
    previous = {sig: signal.signal(sig, request_stop) for sig in handled}
    try:
        return smoke(args, lambda: interrupted)
    except OSError as error:
        print(f"Could not write local evidence: {error}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
