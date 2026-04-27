import random
from pathlib import Path

import jax
import numpy as np
import tifffile
import typer
# from absl import app, flags
from flax import nnx
from tqdm import tqdm

from ctxseg.segmentation.flow import flow_to_mask
from ctxseg.segmentation.utils import center_crop, pad_channel, clean_up_mask, remove_small_instances
from ctxseg.utils.plotting import show_images

app = typer.Typer(pretty_exceptions_enable=False)

# flags.DEFINE_string("model", None, "", required=True)
# flags.DEFINE_string("datapath", None, "", required=True)

jnp = jax.numpy
rngs = nnx.Rngs(random.randint(0, 10000))

# FLAGS = flags.FLAGS

def load_model(model_file):
    import pickle
    from ctxseg.modeling.diffusion import SegP

    params = pickle.load(open(model_file, "rb"))
    model = SegP(patch_size=2, rngs=rngs)
    nnx.update(model, params)

    return model


def get_data(fn):
    stack = tifffile.imread(fn)
    stack = jax.image.resize(stack, (320, 480, 500), 'linear')
    stack = stack - stack.min()
    stack = stack / stack.max()

    gt_label = tifffile.imread(gt)
    gt_label = jax.image.resize(gt_label, (320, 480, 500), 'nearest')
    gt_label = clean_up_mask(gt_label)

@app.command()
def main(
    modelpath: Path,
    datapath: Path,
    output: str = "predictions",
    n_steps: int = 4,
    n_samples: int = 1,
    sigma0: float = 80,
):
    model = load_model(modelpath)
    image_path = datapath / "images"

    for img_fn in image_path.glob("*.tif"):
        stack = tifffile.imread(img_fn)

        D, H, W = stack.shape





if __name__ == "__main__":
    app()
