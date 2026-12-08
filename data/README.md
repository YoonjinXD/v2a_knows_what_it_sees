# data

Only `splits/` and `samples/samples.csv` are tracked. Everything else is git-ignored.

```
data/
  raw/vggsounder/
    labels/       VGGSounder v1.0 labels + HF media index (data/scripts/download_labels.py)
    parquet/      31 HF shards, 31 GB, cluster only (method_b/cluster/01_download.sh)
    clips/        <clip id>/video.mp4 + audio.wav: all 15,446 on the cluster (method_b/cluster/02_prepare_data.sh);
                  the val split only on the laptop (data/scripts/download_split.py --split val, 765 clips, 1.4 GB)
  samples/        ~30 TRAIN clips for the laptop, same layout as clips/ (data/scripts/download_samples.py)
  splits/         train.txt / val.txt / test.txt, one clip id per line (data/scripts/make_splits.py), tracked
  embeddings/     cached frozen PE-AV outputs (phase 3, cluster; ~2 MB per clip, ~30 GB in all)
  models/         frozen encoder weights (pe-av-large, 8.9 GB; data/scripts/download_model.py)
  cache/          the notebooks' per-clip encodings (laptop)
```

**Excluded clips.** `splits/exclude.csv` lists 174 labeled clips whose media can't support their labels: silent audio, or real video/audio shorter than 8 s. The split files are unchanged and loaders drop these clips ([data/reports/exclusions.md](reports/exclusions.md)).

**The test split is locked.** It was made once, by YouTube video, before any training (`data/reports/splits_summary.md` records its sha256). Do not look at its clips or scores until final evaluation, and do not regenerate the split.

The media come from HF `11hu83/vggsound`, the source the `vggsounder` package uses: 15,446 clips with 10 s h264 video at mixed fps and resolution, plus 16 kHz mono wav. 15,069 of these clips have v1.0 labels; the other 377 are not used.

## Scripts (`data/scripts/`)

Run from the repo root with the package installed.

| Script | What it does | Where |
|---|---|---|
| `download_labels.py` | VGGSounder v1.0 labels + HF media index, pinned and sha256-checked → `data/raw/vggsounder/labels/` | both (stdlib only) |
| `check_labels.py` | Label checks and statistics → `data/reports/labels_summary.md`, `class_stats.csv` | both |
| `make_exclusions.py` | Clips with silent or < 8 s media (from the cluster media check) → `data/splits/exclude.csv`, `data/reports/exclusions.md` | laptop |
| `make_splits.py` | Train / val / test by YouTube video, stratified over classes → `data/splits/` (run **once**; locked) | laptop |
| `download_samples.py` | ~30 **train** clips → `data/samples/` + `samples.csv` | laptop |
| `download_split.py --split val` | All usable clips of one split (never test) → `data/raw/vggsounder/clips/` | laptop |
| `download_model.py [--model ast-audioset]` | PE-AV large weights (8.9 GB), or the AST AudioSet tagger (346 MB), pinned and checksummed → `data/models/<model>/` | laptop |
| `extract_parquet.py` | HF parquet shards → `data/raw/vggsounder/clips/<clip>/{video.mp4,audio.wav}` | cluster step 2 |
| `verify_media.py` | Probe clips (length, fps, resolution, sample rate, silence) → `data/reports/media_<name>.md` | both |

Their reports (label statistics, split summary with the test split's sha256, media checks, exclusions) are in `data/reports/`.
