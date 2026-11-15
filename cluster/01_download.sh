#!/bin/bash
# Step 1: download the VGGSounder media (31 parquet shards, 31 GB) and labels into data/raw/vggsounder/.
# Run on the DATA TRANSFER NODE, not the login node (NYU asks for big transfers to go through DTNs):
#   ssh <NetID>@dtn.torch.hpc.nyu.edu
#   cd /scratch/<NetID>/projects/v2a_knows_what_it_sees && bash cluster/01_download.sh
# Needs only curl, sha256sum and python3 (standard library). Resumable: just run it again after an interruption.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO_ROOT"

REV=dc7815aa65132c48f070686e0004180f03b5abcf          # huggingface.co/datasets/11hu83/vggsound, pinned
BASE="https://huggingface.co/datasets/11hu83/vggsound/resolve/$REV/data"
MANIFEST=cluster/manifests/vggsound_hf_parquet.txt     # sha256, file name, size
OUT=data/raw/vggsounder/parquet
mkdir -p "$OUT" results/download

echo "== host $(hostname); free space:"
df -h "$OUT" | tail -1
curl -sfIL -o /dev/null "$BASE/$(awk 'NR==1{print $2}' "$MANIFEST")" \
    || { echo "ERROR: cannot reach huggingface.co from $(hostname)" >&2; exit 1; }

start=$(date +%s)
while read -r sha name size; do
    f="$OUT/$name"
    if [[ -f "$f" && $(stat -c %s "$f") -eq $size ]] && echo "$sha  $f" | sha256sum -c --status; then
        echo "ok (cached)  $name"; continue
    fi
    [[ -f "$f" && $(stat -c %s "$f") -ge $size ]] && rm -f "$f"   # complete but corrupt: start over
    curl -fL --retry 5 --retry-delay 10 -C - -o "$f" "$BASE/$name"
    echo "$sha  $f" | sha256sum -c --status || { echo "ERROR: checksum mismatch for $name; delete it and re-run" >&2; exit 1; }
    echo "ok           $name"
done < "$MANIFEST"

echo "== labels"
python3 scripts/download_labels.py --out data/raw/vggsounder/labels

{
    echo "# Download"
    echo
    echo "- date: $(date -Is); host: $(hostname); repo: $(git rev-parse --short HEAD)"
    echo "- HF revision: \`$REV\`; shards verified against \`$MANIFEST\`: $(ls "$OUT"/*.parquet | wc -l) / $(wc -l < "$MANIFEST")"
    echo "- size on disk: $(du -sh "$OUT" | cut -f1); took $(( ($(date +%s) - start) / 60 )) min"
    echo "- labels (sha256-checked): $(ls data/raw/vggsounder/labels | tr '\n' ' ')"
} | tee results/download/summary.md
echo
echo "Done. Next, on the login node: bash cluster/02_prepare_data.sh"
