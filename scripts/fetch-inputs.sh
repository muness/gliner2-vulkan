#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
checkpoint=https://huggingface.co/fastino/gliner2-base-v1/resolve/f9634218e53580c56edf0de97ca1a7d3f1c2354e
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
    fetch "$checkpoint/$name?download=true" "artifacts/base/$name" "$digest"
done < scripts/checkpoint.sha256
fetch "$fixture" artifacts/benchmark_statistical.py 5820dcb89716a4314c660f8d9557958d4e6f69816e33c62fb6ff79c428e82043
