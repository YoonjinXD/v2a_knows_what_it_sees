# data

Only `splits/` and `samples/samples.csv` are tracked. Everything else is git-ignored.

```
data/
  raw/vggsounder/
    labels/       VGGSounder v1.0 labels + HF media index (scripts/data/download_labels.py)
    parquet/      31 HF shards, 31 GB, cluster only (cluster/01_download.sh)
    clips/        <clip id>/video.mp4 + audio.wav: all 15,446 on the cluster (cluster/02_prepare_data.sh);
                  the val split only on the laptop (scripts/data/download_split.py --split val, 765 clips, 1.4 GB)
  samples/        ~30 TRAIN clips for the laptop, same layout as clips/ (scripts/data/download_samples.py)
  splits/         train.txt / val.txt / test.txt, one clip id per line (scripts/data/make_splits.py), tracked
  embeddings/     cached frozen PE-AV outputs (phase 3, cluster; ~2 MB per clip, ~30 GB in all)
  models/         frozen encoder weights (pe-av-large, 8.9 GB; scripts/data/download_model.py)
  cache/          the notebooks' per-clip encodings (laptop)
```

**Excluded clips.** `splits/exclude.csv` lists 174 labeled clips whose media can't support their labels: silent audio, or real video/audio shorter than 8 s. The split files are unchanged and loaders drop these clips ([results/data/exclusions.md](../results/data/exclusions.md)).

**The test split is locked.** It was made once, by YouTube video, before any training (`results/data/splits_summary.md` records its sha256). Do not look at its clips or scores until final evaluation, and do not regenerate the split.

The media come from HF `11hu83/vggsound`, the source the `vggsounder` package uses: 15,446 clips with 10 s h264 video at mixed fps and resolution, plus 16 kHz mono wav. 15,069 of these clips have v1.0 labels; the other 377 are not used.
