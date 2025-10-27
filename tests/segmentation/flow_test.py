import jax
import numpy as np
import pytest

jpn = jax.numpy

def test_flow():
    from ctxseg.segmentation.flow import mask_to_flow

    mask = np.array([[0, 1, 0],
                      [1, 1, 1],
                      [0, 1, 0]])

    flows = mask_to_flow(mask)

    expected_flows = np.array([
        [[ 0.,  0.],
        [ 1.,  0.],
        [ 0.,  0.]],

       [[ 0.,  1.],
        [ 0.,  0.],
        [ 0., -1.]],

       [[ 0.,  0.],
        [-1.,  0.],
        [ 0.,  0.]]])
    
    assert np.allclose(flows, expected_flows), "Flow computation mismatch"


def test_follow_flows():
    from ctxseg.segmentation.flow import _follow_flows

    dPY = np.array(
        [[ 0.,  1.,  0.],
        [ 0.,  0.,  0.],
        [ 0., -1.,  0.]]
    )
    dPX = np.array(
        [[ 0.,  0.,  0.],
        [ 1.,  0., -1.],
        [ 0.,  0.,  0.]]
    )
    dP = np.stack([dPY, dPX], axis=-1)
    py, px = tuple(np.moveaxis(_follow_flows(dP, niter=1), -1, 0))

    expected_y = np.array(
        [[0., 1., 0.],
        [1., 1., 1.],
        [2., 1., 2.]]
    ) + 0.5 # edge indexing coordinates
    expected_x = np.array(
        [[0., 1., 2.],
        [1., 1., 1.],
        [0., 1., 2.]]
    ) + 0.5
    
    assert np.allclose(py, expected_y) and np.allclose(px, expected_x), "Follow flows computation mismatch"


def test_mask_recovery():
    from ctxseg.segmentation.flow import mask_to_flow, flow_to_mask
    from ctxseg.segmentation.utils import clean_up_mask

    mask = np.array([[0, 1, 0],
                      [1, 1, 1],
                      [0, 1, 0]])

    flows = mask_to_flow(mask)

    recovered_mask = flow_to_mask(flows, min_seed_cnts=2)
    recovered_mask = clean_up_mask(recovered_mask)

    assert np.array_equal(recovered_mask, mask), "Mask recovery from flow failed"


def test_flow_edge_cases():
    from ctxseg.segmentation.flow import mask_to_flow
    mask = np.zeros([256,256], dtype=int)
    flow = mask_to_flow(mask)

    assert np.count_nonzero(flow) == 0

    mask[128, 128] = 10
    flow = mask_to_flow(mask)

    assert np.count_nonzero(flow) == 0

    mask = np.zeros([32, 256,256], dtype=int)
    flow = mask_to_flow(mask)

    assert np.count_nonzero(flow) == 0

    mask[16, 128, 128] = 10
    flow = mask_to_flow(mask)

    assert np.count_nonzero(flow) == 0
