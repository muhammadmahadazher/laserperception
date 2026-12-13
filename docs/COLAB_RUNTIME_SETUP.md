# Google Colab setup smoke

The optional bridge uses [Google's official Colab CLI](https://github.com/googlecolab/google-colab-cli)
from WSL. CI exercises the bridge and the CPU receipt with a fake CLI. It uses no Google account,
runtime, or compute units. The live commands below are for an authenticated workstation and use
only a synthetic text fixture.

## Install and sign in

Open an interactive Ubuntu WSL terminal. The CLI requires Python 3.12 or later. With
[uv](https://docs.astral.sh/uv/getting-started/installation/) available in WSL:

```bash
uv tool install --python 3.12 google-colab-cli==0.8.1
export PATH="$HOME/.local/bin:$PATH"
colab version
colab --help
for cmd in new sessions upload exec download stop usage; do colab "$cmd" --help; done
colab usage
colab sessions
```

If prompted, open the authorization URL printed by `colab usage` and select the intended personal
Google account. Approve Colab access and enter the returned code in that same WSL terminal. Both
commands are read-only with respect to runtime allocation. Keep the CLI's local OAuth, keyring,
session state and history in WSL. Keep authorization URLs and codes out of transcripts and Drive.
The CLI shows account-level balance, aggregate rate and assignment count.

On headless Ubuntu WSL, OAuth needs a working Secret Service keyring across CLI calls. If the
normal WSL terminal has no user D-Bus/Secret Service, install the OS keyring once with
`sudo apt-get install --no-install-recommends gnome-keyring` (omit `sudo` as root). Start a
private session with `dbus-run-session -- bash -l`, then run these commands in that terminal:

```bash
export PATH="$HOME/.local/bin:$PATH"
read -rsp 'Keyring password (choose one on first use): ' lp_colab_keyring_password; printf '\n'
printf '%s' "$lp_colab_keyring_password" | gnome-keyring-daemon --unlock --components=secrets
unset lp_colab_keyring_password
colab usage
colab sessions
```

Keep that terminal open for the smoke so each CLI process can reach the unlocked keyring.

## CPU smoke from the Windows checkout

From the LaserPerception root in PowerShell, stage two small scripts on the local Windows volume
that WSL can read. The Drive-backed checkout and Git metadata stay in place.

```powershell
$id = [guid]::NewGuid().ToString('N').Substring(0, 12)
$stage = Join-Path $env:LOCALAPPDATA "Temp\lp-colab-$id"
New-Item -ItemType Directory -Path $stage | Out-Null
Copy-Item scripts/cloud/colab_smoke.py, scripts/cloud/colab_probe.py -Destination $stage
$linux = (wsl --cd /tmp --exec wslpath -a $stage).Trim()
Write-Output $linux
# For a private D-Bus session stop here and use the WSL instructions below.
wsl --cd $linux --exec bash -lc 'export PATH="$HOME/.local/bin:$PATH"; python3 colab_smoke.py --output cpu'
$cpuResult = $LASTEXITCODE
```

For a private D-Bus session, use the staged path printed above and run the smoke in the
terminal where you signed in with `cd "<printed WSL path>"` and
`python3 colab_smoke.py --output cpu`. Check `$?` there for the exit code.

The bridge creates a unique named session, verifies its backend assignment ID, uploads the
fixture, executes the remote probe, downloads a small receipt, and checks the fixture SHA256.
It uses a named session because the receipt and backend ID must be collected before the VM is
stopped. It stops the recorded assignment, checks the authenticated backend listing, and returns
nonzero for a failed job or unverified teardown. Job and cleanup have separate time budgets
within a five-minute allocation-to-cleanup window. Ctrl+C, TERM and HUP request cleanup after the
current bounded CLI call. Forced process termination and provider outages can require manual
cleanup.

## Optional GPU setup smoke

After CPU success, confirm the intended account and the lowest-cost available accelerator suitable
for a setup probe. T4 is sufficient when available. Use the account's current GPU rate if shown
before connection. The default requires a confirmed rate. Skip GPU allocation if account,
capacity, or the cleanup path cannot be verified.
`colab usage` reports the account's current aggregate rate and does not quote a new GPU. Supply
the confirmed rate in CU/hour, including zero only if the account confirms a zero rate.

```powershell
$gpu = 'T4'
$confirmedRate = Read-Host 'Confirmed account-specific GPU rate in CU/hour'
if ($cpuResult -eq 0) {
    wsl --cd $linux --exec bash -lc 'export PATH="$HOME/.local/bin:$PATH"; python3 colab_smoke.py --output gpu --cpu-evidence cpu --gpu "$1" --confirmed-rate "$2"' _ $gpu $confirmedRate
}
```

If using a private D-Bus session, skip the PowerShell execution lines above. Run each
smoke once from that WSL shell. After a successful CPU smoke, the GPU equivalent is
`python3 colab_smoke.py --output gpu --cpu-evidence cpu --gpu T4 --confirmed-rate <confirmed-rate>`.

When the provider gives no advance rate, a separately authorized one-off T4 setup probe can use
the explicit opt-in below. It verifies the Google account, positive balance, and backend session
listing before attempting one allocation. The opt-in is mutually exclusive with `--confirmed-rate`
and permits only T4. It never retries the allocation or substitutes another accelerator.

```bash
read -r -p 'Expected Google account email: ' lp_colab_account
python3 colab_smoke.py --output gpu --cpu-evidence cpu --gpu T4 \
  --allow-unquoted-t4 --expected-account "$lp_colab_account"
unset lp_colab_account
```

The report marks the advance rate unknown and leaves the five-minute estimate empty. It attempts
one bounded `colab usage` reading during the unquoted probe. This is an account-wide snapshot.

Run at most one GPU allocation for the Phase 1 pass. The receipt records GPU name, ID, VRAM,
driver, compute capability, Python, toolkit/compiler/header/library observations, and installed
package versions using metadata. If stock Torch is installed, it also tries a tiny CUDA tensor
operation with a ten-second limit. Stop immediately after collecting it. Before and after usage
are account snapshots. Rate × five minutes is a planning estimate. A balance delta may include
other sessions and may lag the provider's accounting.

## Verify release and preserve evidence

If release is unverified, run the exact session-specific command printed by the bridge and check
`colab sessions` again. Use the backend ID when available. If a provider interruption left an
assignment without a name, confirm its identity before stopping it. In the matching Colab
session, use **Runtime → Disconnect and delete runtime**. The backend listing should no longer
contain that runtime ID. When the backend cannot be reached, teardown stays unverified.

Copy the evidence directories generated by the smoke into a fresh project capsule, even if the
job failed. The checkout's Drive mount syncs the small reports and receipts. Confirm the capsule
has synced and use the project's [persistence helper](../scripts/cloud/README.md) when using
`lpdrive:` directly.

```powershell
$capsule = Join-Path '_CLOUD_WORK' "$(Get-Date -Format yyyy-MM-dd)_colab-runtime-setup_$id"
$raw = Join-Path $capsule '02_RAW_EVIDENCE'
New-Item -ItemType Directory -Path $raw | Out-Null
foreach ($kind in 'cpu', 'gpu') {
    $source = Join-Path $stage $kind
    if (Test-Path -LiteralPath $source) {
        Copy-Item -LiteralPath $source -Destination $raw -Recurse
    }
}
Get-ChildItem -LiteralPath $raw -Recurse -File | Get-FileHash -Algorithm SHA256
```

## S2 setup comparison

The baseline is the frozen [S2 runtime handoff](m8/M8_S2_RUNTIME_HANDOFF.md) and
[candidate-readiness contract](m8/M8_S2_CANDIDATE_READINESS.md). Compare measured stock Colab
versions in the GPU receipt with those pins. Record stock versions per assignment.
A previous inventory cannot establish the environment or capacity of a fresh worker.

| Area | Isolated S2 environment and remaining check |
| --- | --- |
| Interpreter and numerical packages | Python 3.10 and NumPy 1.23.5. The Colab CLI's Python is a separate local tool environment. |
| Torch stack | Torch `2.1.0+cu118` and torchvision `0.16.0+cu118` from the official cu118 index, `spconv-cu118==2.3.8`, `torch-scatter==2.1.2+pt21cu118`, and the exact candidate-readiness import dependencies. Verify wheel availability and imports on the chosen runtime. |
| CUDA and native extensions | Complete CUDA 11.8 toolkit, GCC/G++ 11, headers and development libraries. Set `CUDA_HOME`, `CC=gcc-11` and `CXX=g++-11`, pass the repository's development checker, and verify all seven pinned upstream imports. Under separate authorization, restore a hash-verified bundle compatible with this ABI and GPU architecture or build from pinned source. Stop on a restore mismatch. Never rebuild implicitly. |
| GPU and capacity | Verify driver compatibility with cu118 and the chosen device's wheel and extension support. Setup inventory does not establish S2 peak memory or corpus throughput. |
| Runtime identity | Any later candidate readiness or inference needs the applicable fresh machine binding, inputs and owner authorization. The smoke does not hydrate data, load a checkpoint, build the detector stack or execute S2. |
