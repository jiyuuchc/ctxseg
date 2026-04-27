from pathlib import Path
from functools import cache

import jax
import numpy as np
import tifffile
from absl import app, flags
from flax import nnx
from tqdm import tqdm

from ctxseg.modeling.diffusion import edm_precond
from ctxseg.segmentation.flow import flow_to_mask, _follow_flows
from ctxseg.segmentation.utils import center_crop, pad_channel, clean_up_mask

flags.DEFINE_string("image", None, "", required=True)
flags.DEFINE_string("label", None, "", required=True)
flags.DEFINE_string("model", "ctxseg_p.pickle", "model file location")

FLAGS = flags.FLAGS

jnp = jax.numpy
rngs = nnx.Rngs(123)

follow_flows = jax.vmap(_follow_flows)

def format_stack(image, crop_size=512, is_label=False):
    if not is_label:
        image = image - image.min()
        image = image / (image.max() + 1e-3)

        image = pad_channel(image[..., None])
    else:
        image = image[..., None]

    D, H, W, _ = image.shape

    get_padding = lambda l: [
        max(0, (crop_size - l) // 2),
        max(0, (crop_size - l + 1) // 2),
    ]

    if min(D, H, W) < crop_size:
        padding = [ get_padding(D), get_padding(H), get_padding(W)]
        image = np.pad(image, padding + [[0,0]])

        D, H, W, _ = image.shape

    image = image[
        (D-crop_size)//2:(D+crop_size)//2,
        (H-crop_size)//2:(H+crop_size)//2,
        (W-crop_size)//2:(W+crop_size)//2,
        :
    ]

    return image.squeeze(-1) if is_label else image


@nnx.jit
def model_fn(model, x_t, sigma, conditional=None):
    model_def, weights = nnx.split(model)

    def _f(x):
        _model = nnx.merge(model_def, weights)
        return edm_precond(_model.predict, sigma_data=1.0)(x, sigma)

    denoised, vjp_f = jax.vjp(_f, x_t)

    if conditional is not None:
        inpaint, mask = conditional
        tangents = jnp.where(mask, inpaint - denoised, 0)
        guidance = vjp_f(tangents)[0]
        denoised = denoised + sigma * guidance

    return denoised


def draw_sample(model, image, *, n=1, steps=4, step_size=2, sigma0=80):
    sigma = sigma0
    r = 1 / step_size

    latent = jax.random.normal(rngs.default(), (n, 512, 512, 2)) * sigma

    e_x = model_fn(model, latent, sigma)

    for k in range(steps - 1):
        sigma = sigma * r
        latent = latent * r + (1-r) * e_x
        e_x = model_fn(model, latent, sigma)
    
    return e_x


def load_model(model_file):
    import pickle
    from ctxseg.modeling.diffusion import SegP

    params = pickle.load(open(model_file, "rb"))
    model = SegP(patch_size=2, rngs=rngs)
    nnx.update(model, params)

    return model


def inference(model, stack):
    assert stack.shape == (512, 512, 512, 3)

    def _process(imgs):
        fp = np.zeros((16,256,256,256,2), dtype='float32')
        for k, img in tqdm(enumerate(imgs)):
            if np.any(img):
                model.set_image(img[None])
                samples = draw_sample(model, img, n=16)
                fp[:, k] = samples[:, 128:-128, 128:-128, :]

        return fp

    print(f"processing x-y")
    data_yx = _process(stack[128:-128])
    dst_yx = (
        follow_flows(data_yx.reshape(-1, 256, 256, 2))
        .reshape(16, 256, 256, 256, 2)
    )

    print(f"processing x-z")
    data_zx = _process(np.moveaxis(stack, 1, 0)[128:-128])
    dst_zx = (
        follow_flows(data_zx.reshape(-1, 256, 256, 2))
        .reshape(16, 256, 256, 256, 2)
    )

    print(f"processing y-z")
    data_zy = _process(np.moveaxis(stack, 2, 0)[128:-128])
    dst_zy = (
        follow_flows(data_zy.reshape(-1, 256, 256, 2))
        .reshape(16, 256, 256, 256, 2)
    )

    return (data_yx, data_zx, data_zy, dst_yx, dst_zx, dst_zy)


@cache
def get_gt():
    gt_label = tifffile.imread(FLAGS.label)
    gt_label = format_stack(gt_label, is_label=True)
    gt_label = gt_label[128:-128, 128:-128, 128:-128]

    gt_label = clean_up_mask(gt_label)

    return gt_label


def eval_label(label):
    from skimage.measure import regionprops
    from ctxseg.segmentation.metrics import mask_intersection

    gt_label = get_gt()

    pred_boxes = np.array([rp.bbox for rp in regionprops(label)])
    gt_boxes = np.array([rp.bbox for rp in regionprops(gt_label)])

    pred_areas = np.array([rp.area for rp in regionprops(label)])
    gt_areas = np.array([rp.area for rp in regionprops(gt_label)])

    mask_its = mask_intersection(label, gt_label, pred_boxes, gt_boxes)    

    pred_bm = pred_areas > 1000
    gt_bm = gt_areas > 1000

    sum_area = pred_areas[:, None] + gt_areas
    ious = mask_its / (sum_area - mask_its + 1e-4)
    ious_ = ious[pred_bm][:, gt_bm]

    np.count_nonzero(ious_>=.5), np.count_nonzero(pred_bm), np.count_nonzero(gt_bm)


def eval_flow(flows, samples = None):
    f_yx, f_zx, f_zy = flows

    if samples is None:
        samples = jax.random.randint(rngs.default(), [3, 256], 0, 16)
    
    s_z, s_y, s_x = samples

    dpyx = np.take_along_axis(f_yx, s_z.reshape(1, 1, -1, 1, 1), 0).squeeze(0)
    dpy1, dpx1 = np.moveaxis(dpyx, -1, 0)
    
    dpzx = np.take_along_axis(f_zx, s_y.reshape(1, 1, -1, 1, 1), 0).squeeze(0)
    dpz1, dpx2 = np.transpose(dpzx, (-1, 1, 0, 2))

    dpzy = np.take_along_axis(f_zy, s_x.reshape(1, 1, -1, 1, 1), 0).squeeze(0)
    dpz2, dpy2 = np.transpose(dpzy, (-1, 1, 2, 0))

    flow_3d = np.stack([
        dpz1 + dpz2,
        dpy1 + dpy2,
        dpx1 + dpx2
    ], axis=-1) / 2

    label = clean_up_mask(flow_to_mask(flow_3d))

    n_tp, n_pr, n_gt = eval(label)

    pr = n_tp / n_pr
    rc = n_tp / n_gt
    f1 = 2 / (1/pr + 1/rc)

    return n_tp, f1


def main(_):
    model = load_model(FLAGS.model)

    stack = tifffile.imread(FLAGS.image)
    stack = format_stack(stack)

    data_yx, data_zx, data_zy, dst_yx, dst_zx, dst_zy = inference(model, stack)

    tps, f1s = [], []
    for k in range(8):
        tp, f1 = eval_flow((data_yx, data_zx, data_zy))
        print(f"Sample {k}: TP = {tp}, F1 = {f1}")
        tps.append(tp)
        f1s.append(f1)
    print(f"Summury: F1 = {sum(f1s)/8}")


if __name__ == "__main__":
    app.run(main)
