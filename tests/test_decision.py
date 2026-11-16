"""The examples from Section 6 of docs/project_overview.md."""
from v2a_offscreen.inference.decision import ABSENT, OFF, ON, UNCERTAIN, decide, decide_clip


def test_section6_table():
    assert decide(0.97, 0.95, 0.92) == ON          # goat bleats in the picture
    assert decide(0.91, 0.04, 0.03) == OFF         # laughter, nobody in the picture
    assert decide(0.91, 0.88, 0.10) == OFF         # person visible but not laughing (S catches it)
    assert decide(0.02, 0.01, 0.01) == ABSENT      # guitar, not in the clip
    assert decide(0.55, 0.50, 0.45) == UNCERTAIN   # unclear case


def test_v1_without_sync():
    assert decide(0.91, 0.04, None) == OFF
    assert decide(0.97, 0.95, None) == ON


def test_clip_skipped_when_uncertain():
    names = ["goat bleating", "people laughing", "unclear"]
    out = decide_clip([(0.97, 0.95, 0.92), (0.91, 0.04, 0.03), (0.55, 0.50, 0.45)], names)
    assert out["off_screen"] == ["people laughing"]
    assert out["skip"] is True


def test_vectorized_rule_matches_scalar_rule():
    import numpy as np

    from v2a_offscreen.inference.decision import ABSENT_CODE, OFF_CODE, ON_CODE, UNCERTAIN_CODE, decide_array

    rng = np.random.default_rng(0)
    a, v, s = rng.random((3, 500))
    names = {ON_CODE: ON, OFF_CODE: OFF, ABSENT_CODE: ABSENT, UNCERTAIN_CODE: UNCERTAIN}
    for sync in (None, s):
        codes = decide_array(a, v, sync)
        expected = [decide(a[i], v[i], None if sync is None else sync[i]) for i in range(500)]
        assert [names[c] for c in codes] == expected
