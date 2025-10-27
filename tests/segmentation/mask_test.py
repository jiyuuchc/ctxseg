import numpy as np
import pytest

def test_remove_border_pixel():
    from ctxseg.segmentation.utils import remove_border_instances
    x = np.array([
        [0, 0, 1, 0],
        [2, 0, 1, 0],
        [0, 3, 3, 0],
        [0, 0, 0, 0],
    ])
    out = remove_border_instances(x)
    expected = np.array([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 3, 3, 0],
        [0, 0, 0, 0]])

    assert out is not x
    assert np.all(out == expected)
