#!/usr/bin/env bash
# Fresh Raspberry Pi Host installation. Never start motors or open devices.
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
checkout_only=false
if [[ ${1:-} == --checkout-only ]]; then
    checkout_only=true
    shift
fi
[[ $# -le 1 && ${1:-} != -* ]] || fail "Usage: bash pi5.sh [--checkout-only] [directory]"
target=${1:-"$HOME/Alohamini_pi5"}
[[ ! -e "$target" && ! -L "$target" ]] || fail "Choose a new checkout directory: $target already exists."
command -v git >/dev/null || fail "Install Git first."

if ! "$checkout_only"; then
    [[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || fail "Host installation requires Linux aarch64."
    if ! command -v conda >/dev/null; then
        for prefix in miniconda3 miniforge3 mambaforge; do
            if [[ -x "$HOME/$prefix/bin/conda" ]]; then
                export PATH="$HOME/$prefix/bin:$PATH"
                break
            fi
        done
    fi
    command -v conda >/dev/null || fail "Install Conda first."
    environments=$(conda env list)
    if grep -Eq '(^alohamini_host[[:space:]]|/alohamini_host[[:space:]]*$)' <<<"$environments"; then
        fail "alohamini_host already exists. Use --checkout-only and review the existing environment."
    fi
fi

git clone --branch pi5 --single-branch --depth 1 --no-tags --filter=blob:none --no-checkout \
    https://github.com/AlohaMini/alohamini-framework.git "$target"
cd "$target"
git sparse-checkout set --no-cone --stdin <<'PATTERNS'
/*
!/*/
/src/
/env/
/deploy/udev/
/deploy/pi5.sh
/examples/debug/
/models/
!/models/**/*.[sS][tT][lL]
!/models/**/*.[oO][bB][jJ]
PATTERNS
git checkout pi5
if "$checkout_only"; then
    exit 0
fi

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
conda create -y -n alohamini_host --file env/explicit-linux-aarch64.txt
host_python() { conda run --no-capture-output -n alohamini_host python "$@"; }
host_python -m pip install --require-hashes --no-build-isolation -r env/host-linux-aarch64.lock
host_python -m pip install --no-deps --no-build-isolation -e '.[host]'
host_python -m pip check
host_python env/verify_host.py
host_python -m alohamini host --help >/dev/null
printf 'Host installed in %s\nActivate with: conda activate alohamini_host\n' "$PWD"
