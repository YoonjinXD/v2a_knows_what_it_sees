"""The decision rule: one threshold on O = σ(z_a)(1 − σ(z_v)); t_a splits the rest into on-screen / absent."""
import numpy as np

from v2a_offscreen.inference.decision import (
    ABSENT_CODE,
    OFF_CODE,
    ON_CODE,
    decide,
    offscreen_classes,
    score,
)


def test_section6_examples():
    t_o, t_a = 0.5, 0.0                                                   # logits below
    assert decide(3.5, 3.0, t_o, t_a) == ON_CODE                          # goat bleats in the picture
    assert decide(2.3, -3.2, t_o, t_a) == OFF_CODE                        # laughter, nobody in the picture
    assert decide(2.3, 2.0, t_o, t_a, z_s=-2.2) == OFF_CODE              # person visible but not laughing (S)
    assert decide(2.3, 2.0, t_o, t_a) == ON_CODE                          # ... the same without the sync head
    assert decide(-4.0, -4.5, t_o, t_a) == ABSENT_CODE                    # guitar, not in the clip


def test_off_screen_is_O_over_t_o():
    z_a = np.array([-3.0, 3.0, 3.0, 0.2])
    z_v = np.array([-3.0, -3.0, 3.0, -3.0])
    o = score(z_a, z_v)
    assert list(decide(z_a, z_v, t_o=0.5, t_a=0.0)) == [ABSENT_CODE, OFF_CODE, ON_CODE, OFF_CODE]
    assert o[3] >= 0.5 and offscreen_classes(z_a, z_v, ["w", "x", "y", "z"], 0.5) == ["x", "z"]
