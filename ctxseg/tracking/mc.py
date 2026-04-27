import numpy as np

def fwd_bkw(trans_prob, emm_prob=None, start_prob=None):
    """Forward–backward algorithm."""
    if start_prob is None:
        f_curr = np.ones([trans_prob[0].shape[0]])
    else:
        f_curr = start_prob
    
    n = len(trans_prob)

    fwd = []

    for k in range(n):
        tb = trans_prob[k]

        assert tb.shape[0] == len(f_curr)

        tb = tb / tb.sum(axis=1, keepdims=True)

        f_curr = (f_curr[:, None] * tb).sum(axis=0)

        if emm_prob is not None:
            f_curr *= emm_prob[k]

        fwd.append(f_curr)

    b_curr = 1 / f_curr
    bkw = []
    for k in range(n-1, -1, -1):
        tb = trans_prob[k]

        assert tb.shape[1] == len(b_curr)

        tb = tb / tb.sum(axis=1, keepdims=True)

        if emm_prob is not None:
            b_curr *= emm_prob[k]

        b_curr = (tb * b_curr).sum(axis=1)

        bkw.insert(0, b_curr)

    # Merging
    posterior = [ f * b for f, b in zip(fwd, bkw)]

    return fwd, bkw, posterior
