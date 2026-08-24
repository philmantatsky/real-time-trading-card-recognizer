# Setting up TAO Toolkit on this machine

TAO Toolkit only runs as a Docker container on Linux, so it needs WSL2 + Ubuntu.
This machine currently has:

- WSL present but **legacy inbox build** `10.0.19041.3636` (`wsl --version` is
  unsupported; `wsl --status` exits 50). Its distro catalog offers only
  unversioned names — see step 1.
- The WSL optional feature **is** enabled (`wsl --list --online` returns a
  catalog), so this is a distro install, not a feature install
- **No distro installed** (`wsl -l -v` prints usage instead of a list)
- **No Docker**
- NVIDIA driver **560.94**, which already supports WSL GPU passthrough — good,
  nothing to do there

## Why not Docker Desktop

Docker Desktop needs Windows administrator to install and a paid licence for
larger orgs. Installing `docker-ce` *inside* the Ubuntu distro avoids both, and
only needs `sudo` within WSL. That reduces the Windows-admin surface to a single
command — step 1 below.

---

## Step 1 — install Ubuntu (needs Windows administrator, once)

> **`wsl --install -d Ubuntu-22.04` fails on this machine** with "Invalid
> distribution name". That is expected: `wsl.exe` here is the **legacy inbox
> build** (`10.0.19041.3636`), whose catalog only lists unversioned names —
> `Ubuntu`, `Debian`, `kali-linux`, `OracleLinux_*`, `SUSE-*`,
> `openSUSE-Tumbleweed`. Versioned names like `Ubuntu-22.04` only exist after WSL
> is updated to the Store-based build. Do step 1a first.

Open **PowerShell as Administrator** (Win+X → "Windows PowerShell (Admin)").

### 1a — `wsl --update` does NOT work here (tried, confirmed)

Skip it. It was attempted on this machine and had no effect: `wsl.exe` stayed at
`10.0.19041.3636`, `wsl --version` still exits non-zero, and the Store package
`MicrosoftCorporationII.WindowsSubsystemForLinux` is still absent. The catalog
therefore stays unversioned, and **`Ubuntu-22.04` will never be installable by
name on this box** without manually installing the Store WSL app first.

Not worth chasing — see the note below on why the version does not matter much.

### 1b — install the distro

Use the plain name. This is the working command on this machine:

```bash
wsl --install -d Ubuntu
```

22.04 is mildly preferred because NVIDIA validates TAO against it, but **it is not
a hard requirement**: TAO ships as a self-contained Docker image, so the host
distro mostly just needs Docker and the NVIDIA Container Toolkit, and 24.04
supports both. Do not block on getting 22.04 exactly.

Expect a **reboot**. Reboot if asked, then re-run the install command if the distro
did not finish.

On first launch Ubuntu asks you to create a UNIX username and password. That
password is for `sudo` *inside* Ubuntu — it is unrelated to your Windows account.

### 1c — confirm it is WSL 2, not WSL 1

GPU passthrough does not exist on WSL 1, so this check is not optional:

```bash
wsl -l -v
```

The `VERSION` column must read `2`. If it reads `1` (substitute your actual distro
name from that listing):

```bash
wsl --set-default-version 2
```

```bash
wsl --set-version Ubuntu 2
```

## Step 2 — run the setup script (no Windows admin needed)

Open the Ubuntu shell (Start menu → Ubuntu) and run:

```bash
bash "/mnt/c/Users/Phill/OneDrive/Desktop/Pokemon Card Reader/scripts/setup_tao_in_wsl.sh"
```

It installs Docker Engine, the NVIDIA Container Toolkit, and the TAO launcher,
then verifies a container can actually see the GPU.

## `ngc config set` is NOT required (and its error message lies)

Running `ngc config set` on this machine fails with:

```
Url: 'https://authn.nvidia.com/token?service=ngc&' is not reachable.
```

**That message is misleading — nothing is unreachable.** Verified from inside WSL:

- `curl` to that exact URL returns **HTTP 401** (reachable; auth simply required)
- TLS verifies cleanly (`ssl_verify_result=0`) against *both* the system CA store
  and the CLI's own bundled `certifi`
- The certificate chain is authentic Amazon → Amazon Root CA 1, so **Avast is not
  intercepting WSL traffic** (unlike on the Windows side)
- All three resolved IPs answer; there is no proxy configured
- `ngc registry model list` works fine **with no config at all**

The important consequence: **public TAO models download anonymously**, so the whole
`ngc config set` step can be skipped. Confirmed working:

```bash
ngc registry model download-version \
  "nvidia/tao/retail_object_recognition:trainable_v1.0" --dest ~/tao-models
```

Only bother with `ngc config set` if you later need a *private* or org-gated model.
If you do, re-run it — the failure appears to be transient or key-entry related,
not a connectivity fault.

## Choosing the pretrained model

`nvidia/tao/retail_object_recognition` is the right starting point, not a generic
ImageNet backbone. It is NVIDIA's reference model for the `ml_recog` task: a
metric-learning embedding trained to separate **many visually similar rigid
objects** retrieved against a gallery. That is structurally the same problem as
identifying one trading card among 20,426.

Versions worth knowing:

| Version | Size | Use |
|---|---|---|
| `trainable_v1.0` | 178 MB | full trainable checkpoint — **start here** |
| `trainable_head_fan_base_v2.0` | 4.4 MB | metric-learning head only, not a full model |
| `deployable_*` | 178-392 MB | inference-only, cannot be fine-tuned |

Both trainable variants are downloaded to `~/tao-models`.

## Step 3 — NGC credentials (only for private models)

> **Run these inside the Ubuntu shell, not PowerShell.** Docker and `ngc` are
> installed *inside* WSL, so from PowerShell they fail with "The term 'docker' is
> not recognized". `bash <script>` works from PowerShell only because `bash.exe`
> is a Windows shim into WSL; `docker` and `ngc` have no such shim.
>
> Get an Ubuntu shell by running `wsl` (or opening Ubuntu from the Start menu).

The script prints these at the end. TAO containers live behind NVIDIA's registry:

1. Free NGC account: <https://ngc.nvidia.com/signin>
2. API key: <https://ngc.nvidia.com/setup/api-key>
3. `docker login nvcr.io` — username is the literal string `$oauthtoken`, password
   is the API key
4. Get the current tag from the
   [TAO container catalog](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/containers/tao-toolkit)
   and pull it

---

## What actually got installed (verified)

`wsl --install -d Ubuntu` on this machine produced **Ubuntu 26.04 LTS "resolute"**
— much newer than the 22.04 originally planned — with **Python 3.14.4 as the only
interpreter**. Everything below was then verified working end to end:

- WSL2 kernel `6.18.33.2-microsoft-standard-WSL2`, `/dev/dxg` present
- `nvidia-smi` inside WSL sees the GTX 1660 SUPER via the projected 560.94 driver
- Docker Engine 29.7.2 + NVIDIA Container Toolkit 1.20.0
- **GPU passthrough into a container confirmed** — `docker run --gpus all
  nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` reports the GPU
- `tao --help` runs (after the two fixes below)

## Two Python-3.14 problems, both fixed in the script

**1. PEP 668 `externally-managed-environment`.** Ubuntu 24.04+ refuses a plain
`pip install` into the system Python. The script now builds a venv at
`~/tao-venv`. Do not "fix" this with `--break-system-packages`.

**2. `ModuleNotFoundError: No module named 'distutils'`.** `nvidia-tao` pins
`docker==4.3.1` (from 2020), whose `credentials/utils.py` does
`import distutils.spawn`. **`distutils` was removed in Python 3.12**, so on 3.14
the launcher dies on import even though `pip install` reported success.

The pin is stale rather than meaningful — the launcher only makes basic
containers/images calls — so the script force-upgrades to `docker>=7.1.0`
afterwards. pip prints a dependency-conflict warning about the overridden pin;
**that warning is expected and safe to ignore.**

If a future TAO release breaks harder on 3.14, the fallback is to skip the
launcher entirely: it is only a convenience wrapper around `docker run`, and
GPU-enabled containers are already proven to work here.

## Known gotchas on this machine

**Do not install an NVIDIA driver inside Ubuntu.** The Windows driver is projected
into WSL through `/usr/lib/wsl/lib`. Installing a Linux driver overwrites that and
breaks CUDA in WSL. This is the most common way people break WSL GPU support.

**Avast may intercept WSL traffic too.** The same TLS interception that broke pip
on the Windows side (see README) can hit `apt` and `docker pull` inside WSL. If you
see certificate errors there, the fix mirrors the Windows one:

```bash
sudo cp "/mnt/c/Users/Phill/OneDrive/Desktop/Pokemon Card Reader/certs/avast-root.pem" /usr/local/share/ca-certificates/avast-root.crt
```

```bash
sudo update-ca-certificates
```

**6 GB VRAM, no tensor cores.** The GTX 1660 SUPER is Turing TU116 (compute 7.5).
TAO 5.x requires compute ≥ 7.0, so it qualifies — but there are no tensor cores,
so INT8 runs on the DP4a integer path and FP16 gains little. Keep training batch
sizes small and pick a compact backbone.

**Disk.** TAO containers are large (tens of GB) and WSL keeps its virtual disk on
C: by default. C: currently has **149.7 GB free**, so there is comfortable room —
just don't let the image cache grow unchecked across multiple TAO tags.
