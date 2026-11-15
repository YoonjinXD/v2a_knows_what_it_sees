"""Stage 2 (Section 7): remove named off-screen sounds with frozen tools. Nothing is trained.

  1. stem separator (Bandsplit RNN [10])  -> dialogue / music / effects
  2. span detector  (PE-A-Frame [4])      -> when does the named sound happen?
  3. separator      (SAM Audio [9])       -> target (removed sound) + residual (kept audio)
  4. verifier       (SAM Audio Judge + FLAM) -> pass: keep clip, fail: drop clip

Removed targets are saved to a stem bank for later research.
"""


def remove_offscreen(audio_path: str, off_screen_labels: list[str], config: dict) -> dict:
    raise NotImplementedError("TODO: wire up stem separator, PE-A-Frame, SAM Audio, verifier")
