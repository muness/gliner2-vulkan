#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
variant=${1:-base}
case "$variant" in
    base) revision=f9634218e53580c56edf0de97ca1a7d3f1c2354e; checksums=scripts/checkpoint.sha256 ;;
    large) revision=d7aa8a2850d175a9227ff80358ea380723d03ad2; checksums=scripts/checkpoint-large.sha256 ;;
    *) echo "Usage: $0 [base|large]" >&2; exit 2 ;;
esac
checkpoint="https://huggingface.co/fastino/gliner2-$variant-v1/resolve/$revision"
fixture=https://raw.githubusercontent.com/Andrew-Chen-Wang/gliner2-mlx/78ed37d8252c1f67c1f3a8e8bb8222b9040f31d8/benchmark_statistical.py

fetch() {
    local url=$1 destination=$2 digest=$3 temporary
    if [[ -f "$destination" ]] && echo "$digest  $destination" | sha256sum --check --status; then
        return
    fi
    mkdir -p "$(dirname "$destination")"
    temporary=$(mktemp "${destination}.XXXXXX")
    if curl --fail --location --silent --show-error --retry 3 "$url" -o "$temporary" &&
        echo "$digest  $temporary" | sha256sum --check --status; then
        mv "$temporary" "$destination"
    else
        rm -f "$temporary"
        echo "Download or checksum failed for $destination" >&2
        return 1
    fi
}

while read -r digest name; do
    fetch "$checkpoint/$name?download=true" "artifacts/$variant/$name" "$digest"
done < "$checksums"
fetch "$fixture" artifacts/benchmark_statistical.py 5820dcb89716a4314c660f8d9557958d4e6f69816e33c62fb6ff79c428e82043
