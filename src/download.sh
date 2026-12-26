#!/usr/bin/env bash
# Same Amazon 2014 5-core reviews and category metadata as the Beauty pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work/data
cd work
fetch() {
    local file=$1 dest="data/$1"
    # Allow an already running standalone download to finish its atomic rename.
    if [[ -f "$dest.part" ]] && fuser -s "$dest.part"; then
        echo "$(date -Is) Waiting for active transfer of $file"
        while [[ -f "$dest.part" ]] && fuser -s "$dest.part"; do sleep 10; done
        sleep 2
    fi
    if [[ -f "$dest" ]] && gzip -t "$dest"; then sha256sum "$dest"; return; fi
    curl -fSL --silent --show-error --connect-timeout 25 --retry 5 --retry-all-errors --max-time 3600 \
        "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/$file" -o "$dest.part"
    gzip -t "$dest.part"
    mv "$dest.part" "$dest"
    sha256sum "$dest"
}
case "$1" in
    Beauty) category=Beauty ;;
    Sports) category=Sports_and_Outdoors ;;
    Toys) category=Toys_and_Games ;;
    *) exit 2 ;;
esac
mkdir -p model/logs
exec 8>"model/logs/${1}_download.lock"
flock 8
fetch "reviews_${category}_5.json.gz" &
pid=$!
fetch "meta_${category}.json.gz"
wait "$pid"
