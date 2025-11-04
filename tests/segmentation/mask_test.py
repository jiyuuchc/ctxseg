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


def test_remove_small_instances():
    from ctxseg.segmentation.utils import remove_small_instances
    x = np.array([
        [0, 0, 1, 0],
        [2, 3, 1, 0],
        [0, 3, 3, 0],
        [0, 0, 0, 0],
    ])
    out = remove_small_instances(x, min_area=2)
    expected = np.array([
        [0, 0, 1, 0],
        [0, 3, 1, 0],
        [0, 3, 3, 0],
        [0, 0, 0, 0]])

    assert out is not x
    assert np.all(out == expected)

    out = remove_small_instances(x, min_area=2, cleanup=True)
    expected = np.array([
        [0, 0, 1, 0],
        [0, 2, 1, 0],
        [0, 2, 2, 0],
        [0, 0, 0, 0]])

    assert out is not x
    assert np.all(out == expected)
