import math
import numpy as np
from ctxseg.segmentation.metrics import LabelMetrics

def test_empty_mask():
    mask = np.array([[0, 1, 0],
                      [1, 1, 1],
                      [0, 1, 0]])
    empty_mask = np.zeros_like(mask)

    m = LabelMetrics()
    m.update(empty_mask, empty_mask)
    results = m.compute()

    assert math.isnan(results['accuracy'])
    assert math.isnan(results['recall'])

    m = LabelMetrics()
    m.update(mask, empty_mask)
    results = m.compute()
    assert results['accuracy'] == 0
    assert math.isnan(results['recall'])

    m = LabelMetrics()
    m.update(empty_mask, mask)
    results = m.compute()
    assert math.isnan(results['accuracy'])
    assert results['recall'] == 0


def test_box_its_symmetry():
    from ctxseg.segmentation.metrics import box_intersection
    boxes_a = np.random.normal(size=[8, 4])
    boxes_b = np.random.normal(size=[12, 4])

    its_a_b = box_intersection(boxes_a, boxes_b)
    its_b_a = box_intersection(boxes_b, boxes_a)

    assert np.allclose(its_a_b, its_b_a.T)
