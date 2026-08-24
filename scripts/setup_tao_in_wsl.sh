#!/usr/bin/env bash
# Set up Docker + NVIDIA Container Toolkit + TAO prerequisites INSIDE WSL2 Ubuntu.
#
# Run this from an Ubuntu (WSL2) shell, not from PowerShell:
#     bash /mnt/c/Users/Phill/OneDrive/Desktop/Pokemon\ Card\ Reader/scripts/setup_tao_in_wsl.sh
#
# Needs sudo inside Ubuntu, but NOT Windows administrator. The only step that
# needs Windows admin is installing the distro itself (see setup_tao_wsl.md).
#
# Deliberately does NOT install an NVIDIA driver inside WSL: the Windows driver
# is projected into WSL via /usr/lib/wsl/lib. Installing a Linux driver here
# breaks that passthrough. This is the single most common way to break WSL CUDA.

set -euo pipefail

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[fail]\033[0m %s\n' "$*"; exit 1; }

# ---------------------------------------------------------------- sanity checks
log "Checking we are inside WSL2"
grep -qi microsoft /proc/version || fail "This is not WSL. Run it inside Ubuntu."
echo "  kernel: $(uname -r)"

log "Checking the Windows GPU driver is projected into WSL"
if [ ! -e /dev/dxg ]; then
    fail "/dev/dxg missing - this distro is WSL1, not WSL2. Convert it:
         wsl --set-version Ubuntu 2   (from an elevated PowerShell)"
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    export PATH="$PATH:/usr/lib/wsl/lib"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
    || fail "nvidia-smi failed inside WSL. Update the *Windows* NVIDIA driver; do
         not install a Linux driver in here."

# ------------------------------------------------------------------ docker-ce
log "Installing Docker Engine (docker-ce) inside Ubuntu"
# docker-ce inside the distro, rather than Docker Desktop, because Docker Desktop
# needs Windows administrator to install and a paid licence for many orgs.
if command -v docker >/dev/null 2>&1; then
    echo "  docker already present: $(docker --version)"
else
    sudo apt-get update -qq
    sudo apt-get install -y -qq ca-certificates curl gnupg lsb-release

    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
        | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg

    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
        | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null

    sudo apt-get update -qq
    sudo apt-get install -y -qq docker-ce docker-ce-cli containerd.io \
        docker-buildx-plugin docker-compose-plugin
fi

# Run docker without sudo. Takes effect on the next login.
sudo usermod -aG docker "$USER" || true

log "Starting the Docker daemon"
# WSL2 has no systemd by default on older images, so fall back to the init script.
sudo service docker start || sudo dockerd >/tmp/dockerd.log 2>&1 &
sleep 5
sudo docker info >/dev/null 2>&1 || fail "Docker daemon did not start. See /tmp/dockerd.log"
echo "  docker daemon is up"

# ------------------------------------------------- nvidia container toolkit
log "Installing the NVIDIA Container Toolkit (GPU passthrough into containers)"
if [ ! -f /etc/apt/sources.list.d/nvidia-container-toolkit.list ]; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
fi
sudo apt-get update -qq
sudo apt-get install -y -qq nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo service docker restart || true
sleep 5

# ------------------------------------------------------------------- verify
log "Verifying a container can see the GPU"
if sudo docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi; then
    printf '\n\033[1;32m==> GPU passthrough works.\033[0m\n'
else
    fail "Container could not see the GPU. Check 'nvidia-ctk runtime configure' output
         and that /etc/docker/daemon.json now lists the nvidia runtime."
fi

# ------------------------------------------------------------ python + ngc
log "Installing TAO launcher prerequisites"
sudo apt-get install -y -qq python3-pip python3-venv unzip

# A venv is mandatory, not stylistic: Ubuntu 24.04+ marks the system Python as
# PEP 668 "externally managed", so a plain `pip install` aborts with
# error: externally-managed-environment.
TAO_VENV="$HOME/tao-venv"
log "Creating TAO virtualenv at $TAO_VENV  ($(python3 --version))"
[ -d "$TAO_VENV" ] || python3 -m venv "$TAO_VENV"
"$TAO_VENV/bin/python" -m pip install --quiet --upgrade pip

log "Installing nvidia-tao"
"$TAO_VENV/bin/python" -m pip install --quiet nvidia-tao

# nvidia-tao pins docker==4.3.1 (2020), whose credentials/utils.py does
# `import distutils.spawn`. distutils was REMOVED in Python 3.12, and Ubuntu
# 26.04 ships only Python 3.14 -- so the launcher dies on import with
# ModuleNotFoundError: No module named 'distutils'.
#
# The pin is stale rather than meaningful: the launcher only uses basic
# containers/images calls, and works fine against the modern SDK. Upgrading is
# the fix. pip prints a dependency-conflict warning here; it is expected and safe.
log "Upgrading the Docker SDK past nvidia-tao's stale distutils-dependent pin"
"$TAO_VENV/bin/python" -m pip install --quiet --upgrade "docker>=7.1.0" 2>/dev/null || true

log "Verifying the TAO launcher runs"
if "$TAO_VENV/bin/tao" --help >/dev/null 2>&1; then
    echo "  tao launcher OK"
else
    warn "The tao launcher still fails to run. This is NOT fatal -- TAO ships as a
       Docker image and can be driven directly with 'docker run'. See
       scripts/setup_tao_wsl.md for the launcher-free path."
fi

# Put the launcher on PATH for future shells.
if ! grep -q 'tao-venv/bin' "$HOME/.bashrc" 2>/dev/null; then
    echo "export PATH=\"\$PATH:$TAO_VENV/bin\"" >> "$HOME/.bashrc"
fi

# ------------------------------------------------------------------- ngc cli
# Needed to download pretrained backbones from NGC. Pulling the TAO *container*
# only needs `docker login nvcr.io`, but fetching pretrained weights goes through
# this CLI.
log "Installing the NGC CLI"
if command -v ngc >/dev/null 2>&1; then
    echo "  already installed: $(ngc --version 2>&1 | head -1)"
else
    # Resolve the current version from the API. The documented '/versions/recent/'
    # alias 404s, and hardcoding a version rots quickly.
    NGC_VER=$(curl -fsSL "https://api.ngc.nvidia.com/v2/resources/nvidia/ngc-apps/ngc_cli/versions" \
        | python3 -c "import json,sys; print(json.load(sys.stdin)['recipe']['latestVersionIdStr'])" 2>/dev/null)

    if [ -z "${NGC_VER:-}" ]; then
        warn "Could not resolve the NGC CLI version; skipping. Install manually from
       https://org.ngc.nvidia.com/setup/installers/cli"
    else
        echo "  latest: $NGC_VER"
        ( cd /tmp \
          && curl -fsSL "https://api.ngc.nvidia.com/v2/resources/nvidia/ngc-apps/ngc_cli/versions/$NGC_VER/files/ngccli_linux.zip" -o ngccli_linux.zip \
          && rm -rf /tmp/ngc-unpack && mkdir -p /tmp/ngc-unpack \
          && unzip -q -o ngccli_linux.zip -d /tmp/ngc-unpack ) || warn "NGC CLI download failed"

        NGC_SRC=$(find /tmp/ngc-unpack -maxdepth 2 -name ngc -type f 2>/dev/null | head -1)
        if [ -n "$NGC_SRC" ]; then
            sudo rm -rf /opt/ngc && sudo mkdir -p /opt/ngc
            sudo cp -r "$(dirname "$NGC_SRC")"/* /opt/ngc/
            sudo chmod +x /opt/ngc/ngc
            sudo ln -sf /opt/ngc/ngc /usr/local/bin/ngc
            echo "  installed: $(ngc --version 2>&1 | head -1)"
        else
            warn "NGC CLI binary not found in the archive; skipping."
        fi
    fi
fi

cat <<'NEXT'

============================================================
 Next steps (these need YOUR credentials, so they are manual)
============================================================

1. Create a free NVIDIA NGC account:   https://ngc.nvidia.com/signin
2. Generate an API key:                https://ngc.nvidia.com/setup/api-key
3. Log Docker in to the NGC registry:

     docker login nvcr.io
       Username: $oauthtoken        <- literally this string
       Password: <your NGC API key>

4. Find the current TAO container tag (they change; do not guess):

     https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/containers/tao-toolkit

5. Pull it, e.g.:

     docker pull nvcr.io/nvidia/tao/tao-toolkit:<TAG>

6. Re-open the Ubuntu shell so your docker group membership applies,
   then you can drop the 'sudo' from docker commands.

The launcher lives in a venv (PEP 668). Either re-open the shell to pick up
the PATH entry, or call it directly:

     ~/tao-venv/bin/tao --help

NEXT
