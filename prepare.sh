#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root="$PWD"
die() { echo "$*" >&2; exit 1; }

# Optionally prepare a single component, using its directory basename.
[[ $# -le 1 ]] || die "Usage: bash prepare.sh [component]"
found=false
while IFS=$'\t' read -r dir url revision; do
    name=${dir##*/}
    [[ $# == 0 || $name == "$1" ]] || continue
    found=true
    echo "Preparing $name"
    if [[ ! -e $dir ]]; then
        mkdir -p -- "$(dirname -- "$dir")"
        git init -q "$dir"
        git -C "$dir" config core.autocrlf false
        git -C "$dir" remote add origin "$url"
    fi
    [[ -d $dir/.git || -f $dir/.git ]] || die "Expected a Git checkout at $dir"
    if ! git -C "$dir" rev-parse --verify HEAD >/dev/null 2>&1; then
        [[ $(git -C "$dir" remote get-url origin) == "$url" ]] || die "Unexpected origin in $dir"
        git -C "$dir" fetch --depth=1 origin "$revision"
        git -C "$dir" checkout --detach "$revision"
    fi
    [[ $(git -C "$dir" rev-parse HEAD) == "$revision" ]] || die "Expected $revision in $dir"
    patch="$root/patches/$name.patch"
    if ! git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$dir" apply "$patch"
    fi
    if [[ $name == MADPose ]]; then
        git -C "$dir" -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --recursive
    fi
    if [[ -d experiments/$dir ]]; then
        while IFS= read -r -d '' src; do
            dest="${src#experiments/}"
            if [[ -e $dest ]]; then
                cmp -s "$src" "$dest" && continue
                # Upgrade a previously published overlay, preserving local edits.
                blob=$(git hash-object --path="$src" "$dest")
                if ! git log --format= --no-abbrev --raw HEAD -- "$src" |
                    awk -v blob="$blob" '$4 == blob { seen = 1 } END { exit !seen }'; then
                    die "Local file differs from $src: $dest"
                fi
            fi
            mkdir -p -- "$(dirname -- "$dest")"
            cp -- "$src" "$dest"
        done < <(find "experiments/$dir" -type d -name '__pycache__' -prune -o -type f -print0)
    fi
done < upstreams.tsv
[[ $found == true ]] || die "Unknown component: ${1:-}"
