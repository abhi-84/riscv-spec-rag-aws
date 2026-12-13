#!/usr/bin/env bash
# setup_dev_ubuntu.sh - Dev toolchain for the Insurellm RAG on AWS project
# Tested target: Ubuntu 22.04 / 24.04 (x86_64 or aarch64)
# Installs: git, curl, unzip, jq, python3 venv/pip, AWS CLI v2, Terraform, Docker Engine
# Safe to re-run: each step skips what is already installed.
# Usage: bash setup_dev_ubuntu.sh   (do NOT run with sudo; it asks for sudo when needed)

set -euo pipefail

GIT_NAME="${GIT_NAME:-abhi-84}"
GIT_EMAIL="${GIT_EMAIL:-abhishek.centos@gmail.com}"

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '\033[1;32m    OK: %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m    WARN: %s\033[0m\n' "$*"; }

if [[ "${EUID}" -eq 0 ]]; then
  echo "Run as your normal user, not root (the script uses sudo where needed)." >&2
  exit 1
fi

. /etc/os-release
if [[ "${ID}" != "ubuntu" ]]; then
  warn "This script targets Ubuntu; detected ${ID}. Continuing anyway."
fi

ARCH="$(uname -m)"
case "${ARCH}" in
  x86_64)  AWSCLI_ARCH="x86_64" ;;
  aarch64) AWSCLI_ARCH="aarch64" ;;
  *) echo "Unsupported architecture: ${ARCH}" >&2; exit 1 ;;
esac
log "Ubuntu ${VERSION_ID} (${VERSION_CODENAME}), arch ${ARCH}"

# 1. Base packages ------------------------------------------------------------
log "Base packages"
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl gnupg lsb-release unzip jq git \
  python3 python3-venv python3-pip
ok "base packages installed"

# 2. Git identity ---------------------------------------------------------------
log "Git identity"
if [[ -z "$(git config --global user.name || true)" ]]; then
  git config --global user.name "${GIT_NAME}"
fi
if [[ -z "$(git config --global user.email || true)" ]]; then
  git config --global user.email "${GIT_EMAIL}"
fi
git config --global init.defaultBranch main
ok "git $(git --version | awk '{print $3}') as $(git config --global user.name) <$(git config --global user.email)>"

# 3. AWS CLI v2 -----------------------------------------------------------------
log "AWS CLI v2"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-${AWSCLI_ARCH}.zip" -o "${TMP}/awscliv2.zip"
unzip -q "${TMP}/awscliv2.zip" -d "${TMP}"
if command -v aws >/dev/null 2>&1; then
  sudo "${TMP}/aws/install" --update
else
  sudo "${TMP}/aws/install"
fi
ok "$(aws --version)"

# 4. Terraform (HashiCorp apt repo) -----------------------------------------------
log "Terraform"
if [[ ! -f /usr/share/keyrings/hashicorp-archive-keyring.gpg ]]; then
  curl -fsSL https://apt.releases.hashicorp.com/gpg \
    | sudo gpg --dearmor -o /usr/share/keyrings/hashicorp-archive-keyring.gpg
fi
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/hashicorp-archive-keyring.gpg] https://apt.releases.hashicorp.com ${VERSION_CODENAME} main" \
  | sudo tee /etc/apt/sources.list.d/hashicorp.list >/dev/null
sudo apt-get update -y
sudo apt-get install -y terraform
ok "$(terraform -version | head -1)"

# 5. Docker Engine (Docker apt repo) ----------------------------------------------
log "Docker Engine"
sudo install -m 0755 -d /etc/apt/keyrings
if [[ ! -f /etc/apt/keyrings/docker.asc ]]; then
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
fi
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
sudo apt-get update -y
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
if ! id -nG "${USER}" | grep -qw docker; then
  sudo usermod -aG docker "${USER}"
  DOCKER_GROUP_ADDED=1
else
  DOCKER_GROUP_ADDED=0
fi
ok "$(docker --version)"

# 6. Summary ------------------------------------------------------------------------
log "Summary"
echo "  git:       $(git --version)"
echo "  aws:       $(aws --version 2>&1)"
echo "  terraform: $(terraform -version | head -1)"
echo "  docker:    $(docker --version)"
echo "  python:    $(python3 --version)"


if [[ "${DOCKER_GROUP_ADDED}" -eq 1 ]]; then
  warn "Added to the docker group: log out/in (or run newgrp docker) before using docker without sudo."
fi
