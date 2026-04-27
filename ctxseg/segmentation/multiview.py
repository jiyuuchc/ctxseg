import logging

import jax
import numpy as np
import optax

from .utils import pad_channel

jnp = jax.numpy
logger = logging.getLogger(__name__)

_n = lambda x: jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-10

def process_stack(model, stack, x_in, sigma, *, batch=8):
    _pad_channel = lambda x : pad_channel(x[..., None])

    def process(_stack, x):
        g = []
        
        for i in range(0, _stack.shape[0], batch):
            img_batch = _pad_channel(_stack[i:i+batch])
        
            x_batch = x[i:i+batch]
            
            model.set_image_2d(img_batch)
        
            g.append(model.predict_2d(x_batch, sigma))
        
        return jnp.concatenate(g)

    logger.info(f"Processing stack {stack.shape[:3]} ...")

    logger.info("Processing y-x view ...")
    g_yx = process(stack, x_in[0])

    logger.info("Processing z-x view ...")
    g_zx = process(jnp.moveaxis(stack, 1, 0), jnp.moveaxis(x_in[1], 1, 0))
    g_zx = jnp.moveaxis(g_zx, 0, 1)

    logger.info("Processing z-y view ...")
    g_zy = process(jnp.moveaxis(stack, 2, 0), jnp.moveaxis(x_in[2], 2, 0))
    g_zy = jnp.moveaxis(g_zy, 0, 2)

    return g_yx, g_zx, g_zy



def _gradient_fusion(g2d, *, n_steps=200, lr=0.02):
    g_yx, g_zx, g_zy = g2d
    n2d = _n(jnp.stack(g2d)).mean(axis=0)

    def _s(flows, dim):
        window = [1, 1, 1, 1]
        window[dim] = 5
    
        w = (flows ** 2).sum(axis=-1, keepdims=True)
        t = jax.lax.reduce_window(flows * w, 0, jax.lax.add, window, (1,1,1,1), 'same')
        t = t / jax.lax.reduce_window(w, 0, jax.lax.add, window, (1,1,1,1), 'same')
        return t

    def fusion_loss(gh_zyx, g_yx, g_zx, g_zy, n_yx, n_zx, n_zy):
        gh_yx = gh_zyx[..., [1,2]]
        gh_zx = gh_zyx[..., [0,2]]
        gh_zy = gh_zyx[..., [0,1]]
        
        loss = (
            ((gh_yx * n_yx / _n(gh_yx) - g_yx) ** 2).mean()
            + ((gh_zx * n_zx / _n(gh_zx) - g_zx) ** 2).mean()
            + ((gh_zy * n_zy / _n(gh_zy) - g_zy) ** 2).mean()
        ) / 3
    
        return loss
    
    g_yx, g_zx, g_zy = _s(g_yx, 0), _s(g_zx, 1), _s(g_zy, 2)
    n_yx, n_zx, n_zy = _n(g_yx), _n(g_zx), _n(g_zy)

    g3d = 0.5 * jnp.stack([
        g_zy[..., 0] + g_zx[..., 0],
        g_zy[..., 1] + g_yx[..., 0],
        g_zx[..., 1] + g_yx[..., 1],
    ], axis=-1)
    opt = optax.adam(lr)
    opt_state = opt.init(g3d)

    for _ in range(n_steps):
        _, grads = jax.value_and_grad(fusion_loss)(g3d, g_yx, g_zx, g_zy, n_yx, n_zx, n_zy)
        updates, opt_state = opt.update(grads, opt_state)
        g3d = optax.apply_updates(g3d, updates)
        g3d = g3d / _n(g3d)
    
    g2d = jnp.stack([
        g3d[..., [1,2]] / _n(g3d[..., [1,2]]) * n2d, 
        g3d[..., [0,2]] / _n(g3d[..., [0,2]]) * n2d, 
        g3d[..., [0,1]] / _n(g3d[..., [0,1]]) * n2d,
    ])

    g3d = g3d * n2d

    return g3d, g2d


def gradient_fusion(g2d, *, n_steps=200, lr=0.02, batch=16):
    logger.info(f"Fusing 2d gradient: {n_steps} steps with {lr=}...")

    g3d_out, g2d_out = [], []
    for k in range(0, g2d[0].shape[2], batch):
        g2d_ = [g[:, :, k:k+batch, :] for g in g2d]
        results = _gradient_fusion(g2d_, n_steps=n_steps, lr=lr)
        g3d_out.append(results[0])
        g2d_out.append(results[1])
    
    g3d_out = jnp.concatenate(g3d_out, axis=2)
    g2d_out = jnp.concatenate(g2d_out, axis=3)

    return g3d_out, g2d_out


def gradient_fusion_simple(g2d):
    g_yx, g_zx, g_zy = g2d

    def _s(flows, dim):
        window = [1, 1, 1, 1]
        window[dim] = 5
    
        w = jnp.abs(flows).sum(axis=-1, keepdims=True)
        t = jax.lax.reduce_window(flows * w, 0, jax.lax.add, window, (1,1,1,1), 'same')
        t = t / jax.lax.reduce_window(w, 0, jax.lax.add, window, (1,1,1,1), 'same')
        return t

    sq = lambda x: (x ** 2) * jnp.sign(x)
    sqr = lambda x: jnp.sqrt(jnp.abs(x)) * jnp.sign(x)

    g_yx, g_zx, g_zy = _s(sq(g_yx), 0), _s(sq(g_zx), 1), _s(sq(g_zy), 2)

    g3d = sqr(0.5 * jnp.stack([
        g_zy[..., 0] + g_zx[..., 0],
        g_zy[..., 1] + g_yx[..., 0],
        g_zx[..., 1] + g_yx[..., 1],
    ], axis=-1))

    g2d = jnp.stack([
        g3d[..., [1,2]], 
        g3d[..., [0,2]], 
        g3d[..., [0,1]],
    ])

    return g3d, g2d
