import pickle
import random
from pathlib import Path

import jax
import numpy as np
import tifffile
from absl import app, flags
from flax import nnx
from tqdm import tqdm
from skimage.util import random_noise
from skimage.filters import gaussian

from ctxseg.modeling.diffusion import edm_precond
from ctxseg.segmentation.utils import center_crop, pad_channel
from ctxseg.segmentation.flow import flow_to_mask

flags.DEFINE_string("model", None, "", required=True)
flags.DEFINE_string("datapath", None, "", required=True)
flags.DEFINE_string("dataset", None, "",)
flags.DEFINE_string("noise", None, "type of noise to add, or None")
flags.DEFINE_boolean("crop", True, "whether crop (deafult) or resize the image")
flags.DEFINE_integer("nsteps", 4, "dm steps")
flags.DEFINE_integer("nsamples", 8, "number of samples for each image")
flags.DEFINE_string("logpath", "dm_prediction", "dir to save inference results")
flags.DEFINE_float("sigmamax", 80, "ODE max sigma")
flags.DEFINE_float("stepsize", 2, "ODE stepsize")
flags.DEFINE_integer("niter", 500, "")
flags.DEFINE_float("threshold", 0.1, "")
flags.DEFINE_float("maxflowerr", 0., "")


jnp = jax.numpy
rngs = nnx.Rngs(random.randint(0, 10000))

FLAGS = flags.FLAGS

@nnx.jit
def model_fn(model, x_t, sigma):
    return edm_precond(model.predict, sigma_data=1.0)(x_t, sigma)


def predict(model, image, n):
    model.set_image(image[None])

    n = FLAGS.nsamples
    r = 1 / FLAGS.stepsize
    sigma = FLAGS.sigmamax

    latent = jax.random.normal(rngs.default(), (n, 512, 512, 2)) * sigma

    e_x = model_fn(model, latent, sigma)

    for k in range(FLAGS.nsteps - 1):
        sigma = sigma * r
        latent = latent * r + (1-r) * e_x
        e_x = model_fn(model, latent, sigma)

    return e_x


def segment_image(model, image, gt_mask):
    n = FLAGS.nsamples
    image = pad_channel(image/image.max())
    h, w = image.shape[:2]

    if FLAGS.crop:
        image = center_crop(image)
        gt_mask = center_crop(gt_mask).squeeze(-1)

        gt_mask = gt_mask[:h, :w]

        flow = predict(model, image, n)
        flow = flow[:, :h, :w]

        image = image[:h, :w]
    
    else: # resize
        img = jax.image.resize(image, (512, 512, 3), 'linear')
        flow = predict(model, img, n)
        flow = jax.image.resize(flow, (n, h, w, 2), 'linear')

    return flow, image, gt_mask


def load_model():
    from ctxseg.training.utils import EMAOptimizer

    if FLAGS.model.startswith("http"):
        return FLAGS.model

    cp = Path(FLAGS.model)

    with open(cp, "rb") as f:
        target = pickle.load(f)

    if isinstance(target, EMAOptimizer):
        model = target.ema_model
    elif isinstance(target, nnx.Optimizer):
        model = target.model
    elif isinstance(target, nnx.Module):
        model = target
    else:
        from ctxseg.modeling.diffusion import SegP
    
        model = SegP(patch_size=2, rngs=rngs)
        nnx.update(model, target)

    del target

    return model


def get_ds(name):
    ds_path = Path(FLAGS.datapath) / name
    if ds_path.exists() and ds_path.is_dir():
        def _ds_gen():
            import imageio.v2 as imageio
            for mask_fn in (ds_path).glob("*_label.tif"):
                mask = imageio.imread(mask_fn).astype("uint16")
                img_name = mask_fn.name.replace("_label","")
                img = imageio.imread(ds_path/img_name)
                if img.ndim == 2:
                    img = img[..., None]

                if FLAGS.noise == 'p1':
                    img = (img / img.max() * 128).astype('uint8')
                    img = random_noise(img, mode='poisson')
                elif FLAGS.noise == 'p2':
                    img = (img / img.max() * 96).astype('uint8')
                    img = random_noise(img, mode='poisson')
                elif FLAGS.noise == 'g1':
                    img = gaussian(img, sigma=1.5, channel_axis=-1)
                elif FLAGS.noise == 'g2':
                    img = gaussian(img, sigma=3, channel_axis=-1)
                else:
                    assert FLAGS.noise is None, "unknown noise type"

                yield dict(
                    image=img.astype('float32'),
                    label=mask.astype('uint16'),
                    img_id=img_name.split('.')[0],
                )
        return _ds_gen()
    else:
        raise ValueError(f"dataset {name} not found")


def main(_):
    model = load_model()

    if FLAGS.dataset is None:
        p = Path(FLAGS.datapath)
        datasets = [x.name for x in p.iterdir() if x.is_dir()]
    else:
        datasets = [FLAGS.dataset]

    for ds_name in datasets:
        print(f"============ {ds_name} ==========")
        ds = get_ds(ds_name)
        dst_dir = Path(FLAGS.logpath)/ds_name
        dst_dir.mkdir(exist_ok=True, parents=True)
        for data in tqdm(ds):
            flow, img, gt = segment_image(model, data['image'], data['label'])
            tifffile.imwrite(dst_dir/f'{data["img_id"]}_pred.tif', np.moveaxis(flow, -1, 0))
            tifffile.imwrite(dst_dir/f'{data["img_id"]}.tif', (img*255).astype('uint8'))            
            tifffile.imwrite(dst_dir/f'{data["img_id"]}_label.tif', gt.astype('uint16'))

            mask = flow_to_mask(
                flow,
                niter=FLAGS.niter,
                threshold=FLAGS.threshold,
                max_flow_err=FLAGS.maxflowerr,
            )
            tifffile.imwrite(dst_dir/f'{data["img_id"]}_output.tif', mask.astype('uint16'))

if __name__ == "__main__":
    app.run(main)
