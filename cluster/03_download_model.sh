#!/bin/bash
# Step 3: download the frozen encoder (PE-AV large, 8.9 GB) into data/models/pe-av-large/, pinned and checksummed.
# Run on the DATA TRANSFER NODE (compute nodes may not reach the internet):
#   ssh <NetID>@dtn.torch.hpc.nyu.edu
#   cd /scratch/<NetID>/projects/v2a_knows_what_it_sees && bash cluster/03_download_model.sh
# Resumable: run it again after an interruption.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO_ROOT"

MODEL=pe-av-large
REV=0d24878d4107d64bef49e53602fc34ce6f94f6d8          # huggingface.co/facebook/pe-av-large, pinned
BASE="https://huggingface.co/facebook/$MODEL/resolve/$REV"
MANIFEST="cluster/manifests/$MODEL.txt"
OUT="data/models/$MODEL"
mkdir -p "$OUT" results/download

while read -r sha name size; do
    f="$OUT/$name"
    if [[ -f "$f" && $(stat -c %s "$f") -eq $size ]] && echo "$sha  $f" | sha256sum -c --status; then
        echo "ok (cached)  $name"; continue
    fi
    [[ -f "$f" && $(stat -c %s "$f") -ge $size ]] && rm -f "$f"
    curl -fL --retry 5 --retry-delay 10 -C - -o "$f" "$BASE/$name"
    echo "$sha  $f" | sha256sum -c --status || { echo "ERROR: checksum mismatch for $name; delete it and re-run" >&2; exit 1; }
    echo "ok           $name"
done < "$MANIFEST"

{
    echo "# Model download"
    echo
    echo "- date: $(date -Is); host: $(hostname); repo: $(git rev-parse --short HEAD)"
    echo "- facebook/$MODEL at \`$REV\`: $(wc -l < "$MANIFEST") files verified against \`$MANIFEST\`; $(du -sh "$OUT" | cut -f1)"
} | tee results/download/model.md
echo
echo "Done. Next, on the login node: bash cluster/04_extract.sh smoke"
