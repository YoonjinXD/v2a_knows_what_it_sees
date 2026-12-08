# Embedding checks

## pe-av-large

Encoder `data/models/pe-av-large`, created 2026-11-28T17:16:03, transformers 5.23.0, torch 2.11.0+cu128.

| Split | Clips in split | Extracted | Missing |
|---|---|---|---|
| train | 12,798 | 12,798 | 0 |
| val | 778 | 778 | 0 |
| test | 1,493 | 1,493 | 0 |

- Clips that failed to decode: 0
- Shapes per clip: audio_tokens (250, 1792), video_tokens (300, 1792), audio_emb (1024,), video_emb (1024,), av_emb (1024,), audio_cls (1792,), video_cls (1792,), av_cls (1792,)
- NaN/Inf in a 200-clip sample: none
- Real audio tokens < 250: 599 clips; real frames < 300: 582 clips (padded)
- Logit params: {'audio_text_scale': 2.2198870182037354, 'audio_text_bias': -10.114439010620117, 'video_text_scale': 2.2657525539398193, 'video_text_bias': -10.04222297668457, 'av_text_scale': 2.291152238845825, 'av_text_bias': -10.010307312011719}
- Disk: 29G
- Speed per shard (last report): 0.55, 0.89, 0.55, 0.54, 0.54, 0.54, 0.54, 0.55 clips/s; GPUs: NVIDIA A100-SXM4-80GB, NVIDIA L40S

## ast-audioset (AudioSet tagger)

- date: 2026-12-04T10:50:31; model: `data/models/ast-audioset` (MIT/ast-finetuned-audioset-10-10-0.4593 at `f826b80`); out: `data/embeddings/ast-audioset`
- shard 1 of 1: 15,069 / 15,069 clips written; 0 failed to load; 0 with NaN/inf tokens
- per clip: 102 tokens x 768 (pooled clip token + 101 time steps of 0.1 s) and 527 AudioSet logits

Top AudioSet labels of `oRLzsvwP-0I_000030` (val; check by eye):

- Speech: 0.49
- Vehicle: 0.37
- Wind noise (microphone): 0.18
- Wind: 0.16
- Fixed-wing aircraft, airplane: 0.11
