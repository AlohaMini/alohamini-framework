#!/usr/bin/env bash
# Publish the tree tested by the ARM64 job. Never modify the development index.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 ]] || { echo "Usage: $0 TESTED_TREE" >&2; exit 2; }
source_commit=$(git rev-parse HEAD)
remote_main=$(git ls-remote --exit-code origin refs/heads/main | cut -f1)
if [[ $source_commit != "$remote_main" ]]; then
    echo "main has moved. Skipping the superseded release."
    exit 0
fi
tmp=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$tmp"' EXIT
python3 scripts/build_pi_release.py "$tmp/release"
gitdir=$(git rev-parse --absolute-git-dir)
release_git() {
    GIT_INDEX_FILE="$tmp/index" git -C "$tmp/release" --git-dir="$gitdir" \
        --work-tree="$tmp/release" "$@"
}
release_git add --force --all -- .
tree=$(release_git write-tree)
[[ $tree == "$1" ]] || { echo "Release differs from the tested tree" >&2; exit 1; }

ref=refs/heads/pi-release
previous=$(git ls-remote origin "$ref" | cut -f1)
parents=()
if [[ -n $previous ]]; then
    git fetch --no-tags origin "$ref"
    [[ $(git rev-parse FETCH_HEAD) == "$previous" ]] || exit 1
    if [[ $(git rev-parse "$previous^{tree}") == "$tree" ]]; then
        echo "Host files unchanged."
        exit 0
    fi
    parents=(-p "$previous")
fi
commit=$(git commit-tree "$tree" "${parents[@]}" -m "Host release from main $source_commit")
git push origin "$commit:$ref"
