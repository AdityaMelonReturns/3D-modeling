"""The 3D scale step must use the measured ruler body length (17.0 cm), not the 0-15 cm marks.

    pytest -q        (needs only numpy, scipy, pillow)
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def test_ruler_body_length():
    from pipeline import scale
    assert scale.RULER_LENGTH_M == 0.17
