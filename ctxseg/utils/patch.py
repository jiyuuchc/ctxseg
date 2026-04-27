from functools import wraps

import jax

jnp = jax.numpy

def to_patches(images, *, GS=512):
    def _to_patches(image):
        H, W, _ = image.shape
        padding = [[0, max(0, GS-H)], [0, max(0, GS-W)], [0,0]]
        image = jnp.pad(image, padding)

        overlap = GS // 8
        H, W, _ = image.shape
        stack = []
        for yc in range(0, H - overlap, GS-overlap):
            for xc in range(0, W - overlap, GS-overlap):
                if yc + GS > H: yc = H - GS
                if xc + GS > W: xc = W - GS
                patch = image[yc:yc+GS, xc:xc+GS]
                assert patch.shape[:2] == (GS, GS)
                stack.append(patch)

        return jnp.stack(stack)

    if images.ndim == 3:
        images = images[None]
    
    assert images.ndim == 4, f"invalid input image dim {images.shape}"

    return jnp.concatenate([_to_patches(x) for x in images])


def from_patches(patches, orig_shape, *, GS=512):
    squeeze = len(orig_shape) == 3
    if squeeze:
        orig_shape = (1,) + tuple(orig_shape)
    
    B, H0, W0, C = orig_shape
    
    overlap = GS // 8
    
    def _from_patches(section):
        H, W = max(H0, GS), max(W0, GS)
        y = jnp.zeros((H, W, C))
        cnts = jnp.zeros((H, W, 1))

        k = 0
        for yc in range(0, H - overlap, GS-overlap):
            for xc in range(0, W - overlap, GS-overlap):
                if yc + GS > H: yc = H - GS
                if xc + GS > W: xc = W - GS

                cnts = cnts.at[yc:yc+GS, xc:xc+GS].add(1)
                y = y.at[yc:yc+GS, xc:xc+GS].add(section[k])
                k += 1

        y = (y / cnts)[:H0, :W0, :]

        return y

    patches = patches.reshape(B, -1, * patches.shape[1:])

    y = jnp.stack([_from_patches(p) for p in patches])

    assert y.shape == orig_shape

    if squeeze: y = y.squeeze(0)

    return y


def patcherize(fn, *, GS=512):
    """ wraps a image processing fuction whose input needs be a 4d tensor of specific dim, ie. image patchs.
        The functon should return a tensor of the same shape
    Args:
        fn: f: (B, GS, GS, C) -> (B, GS, GS, C)
        GS: patch size
    """
    @wraps(fn)
    def _f(x, *args, **kwargs):
        orig_shape = x.shape

        x_patches = to_patches(x, GS=GS)

        y_patches = fn(x_patches, *args, **kwargs)

        y = from_patches(y_patches, orig_shape, GS=GS)

        return y

    return _f
