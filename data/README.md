# data

Tracked: `splits/`, `samples/samples.csv`, `manifests/` (pinned checksums of every download) and `reports/`.
Everything else is downloaded or made by the pipeline ([method_b/pipeline/](../method_b/pipeline/README.md)) and is
git-ignored.

```
data/
  raw/vggsounder/
    labels/       VGGSounder v1.0 labels + HF media index (data/scripts/download_labels.py)
    parquet/      31 HF shards, 31 GB (method_b/pipeline/01_download_data.sh)
    clips/        <clip id>/video.mp4 + audio.wav: all 15,446 (method_b/pipeline/02_prepare_data.sh), or only
                  the val split (data/scripts/download_split.py --split val, 765 clips, 1.4 GB)
  samples/        ~30 TRAIN clips to look at, same layout as clips/ (data/scripts/download_samples.py)
  manifests/      sha256 (or git blob sha1) and size of every pinned download, tracked
  splits/         train.txt / val.txt / test.txt, one clip id per line (data/scripts/make_splits.py), tracked
  embeddings/     cached frozen encoder outputs (method_b/pipeline/04_extract_pe_av.sh; ~2 MB per clip, ~30 GB)
  models/         frozen encoder weights (pe-av-large, 8.9 GB; data/scripts/download_pinned.py)
  cache/          the notebooks' per-clip encodings
```

**Excluded clips.** `splits/exclude.csv` lists 174 labeled clips whose media can't support their labels: silent audio, or real video/audio shorter than 8 s. The split files are unchanged and loaders drop these clips ([reports/exclusions.md](reports/exclusions.md)).

**The test split is locked.** It was made once, by YouTube video, before any training (`data/reports/splits_summary.md` records its sha256). Do not look at its clips or scores until final evaluation, and do not regenerate the split.

The media come from HF `11hu83/vggsound`, the source the `vggsounder` package uses: 15,446 clips with 10 s h264 video at mixed fps and resolution, plus 16 kHz mono wav. 15,069 of these clips have v1.0 labels; the other 377 are not used.

## Scripts (`data/scripts/`)

Run from the repo root with the package installed.

| Script | What it does |
|---|---|
| `download_labels.py` | VGGSounder v1.0 labels + HF media index, pinned and sha256-checked → `data/raw/vggsounder/labels/` |
| `download_pinned.py media\|pe-av-large\|ast-audioset` | The media shards (31 GB) or an encoder's weights, checked against `data/manifests/` |
| `download_split.py --split val` | All usable clips of one split (never test), clip by clip → `data/raw/vggsounder/clips/` |
| `download_samples.py` | ~30 **train** clips → `data/samples/` + `samples.csv` |
| `extract_parquet.py` | HF parquet shards → `data/raw/vggsounder/clips/<clip>/{video.mp4,audio.wav}` |
| `verify_media.py` | Probe clips (length, fps, resolution, sample rate, silence) → `data/reports/media_<name>.md` |
| `check_labels.py` | Label checks and statistics → `data/reports/labels_summary.md`, `class_stats.csv` |
| `make_exclusions.py` | Clips with silent or < 8 s media (from the media check) → `data/splits/exclude.csv`, `data/reports/exclusions.md` |
| `make_splits.py` | Train / val / test by YouTube video, stratified over classes → `data/splits/` (made **once**; locked) |

`data/reports/` holds what they wrote for this project: label statistics, the split summary with the test split's
sha256, media checks, exclusions, download and embedding checks.
