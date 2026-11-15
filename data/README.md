# data (not tracked by git)

```
data/
  raw/          VGGSound clips, VGGSounder labels, vggsound_classes.txt (309 names)
  processed/    decoded frames / resampled audio, if needed
  embeddings/   cached frozen PE-AV outputs (video 300x1024, audio 250x1024, fused 250x1024, text 309x1024)
  splits/       train / val / test clip-id lists, split by video (tracked)
```

Rule: the test split is made once, by video, before any training. Nobody opens it until the final evaluation.
