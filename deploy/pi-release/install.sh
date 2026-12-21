#!/usr/bin/env bash
# Fresh Raspberry Pi Host installation. Never start motors or open devices.
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
cd "$(dirname "$0")"
[[ $# == 0 ]] || fail "Usage: bash install.sh"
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
    fail "alohamini_host already exists. Activate it and run python env/manage.py check --role host before updating."
fi

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
conda create -y -n alohamini_host --file env/explicit-linux-aarch64.txt
host_python() { conda run --no-capture-output -n alohamini_host python "$@"; }
host_python -m pip install --require-hashes --no-build-isolation -r env/host-linux-aarch64.lock
host_python -m pip install --no-deps --no-build-isolation -e '.[host]'
host_python -m pip check
host_python env/verify_host.py
host_python -m alohamini env check --role host
host_python -m alohamini host --help >/dev/null
printf 'Host installed in %s\nActivate with: conda activate alohamini_host\n' "$PWD"
