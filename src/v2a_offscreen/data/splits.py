"""Split by video before training; lock the test part away (Sections 8, 10)."""
import random


def split_by_video(
    clip_ids: list[str], video_of: dict[str, str], test_size: int, val_fraction: float, seed: int = 0
) -> dict[str, list[str]]:
    """Assign whole videos to train / val / test so no video appears in two splits."""
    videos = sorted({video_of[c] for c in clip_ids})
    random.Random(seed).shuffle(videos)

    clips_per_video: dict[str, list[str]] = {}
    for c in clip_ids:
        clips_per_video.setdefault(video_of[c], []).append(c)

    test, rest_videos = [], []
    for v in videos:
        if len(test) < test_size:
            test.extend(clips_per_video[v])
        else:
            rest_videos.append(v)

    n_val = int(len(rest_videos) * val_fraction)
    val = [c for v in rest_videos[:n_val] for c in clips_per_video[v]]
    train = [c for v in rest_videos[n_val:] for c in clips_per_video[v]]
    return {"train": train, "val": val, "test": test}
