import pickle
import numpy as np
import tifffile
import pandas as pd
from absl import app, flags
from pathlib import Path
from tqdm import tqdm
from ctxseg.segmentation.flow import flow_to_mask
from ctxseg.segmentation.utils import remove_small_instances, clean_up_mask
from ctxseg.segmentation.metrics import LabelMetrics, MultiLabelMetrics

flags.DEFINE_string("logpath", None, "dir for inference results", required=True)
flags.DEFINE_string("dataset", None, "")
flags.DEFINE_integer("niter", 1000, "")
flags.DEFINE_float("threshold", 0.1, "")
flags.DEFINE_float("maxflowerr", 0., "")
flags.DEFINE_integer("minsize", 100, "Min cell size")
flags.DEFINE_bool("use_cache", True, "Whether to use cached output file")

FLAGS = flags.FLAGS

def _keep_max(metric, micro_results):
    micro_results = micro_results.set_index(np.arange(micro_results.shape[0]))
    idx = micro_results.groupby(['image_id'])['instance_dice'].idxmax()
    sid = micro_results.loc[idx].set_index('image_id')['sample']
    sid = dict(sid)
    
    mm = LabelMetrics()
    for k, sample_id in enumerate(metric.sample_ids):
        sample_n = sid[sample_id]
        m = metric.metrics[sample_n]
        mm.pred_areas.append(m.pred_areas[k])
        mm.gt_areas.append(m.gt_areas[k])
        mm.pred_scores.append(m.pred_scores[k])
        mm.gt_scores.append(m.gt_scores[k])
        mm.ious.append(m.ious[k])

    return mm

def _eval(dataset):
    metric = None

    root = Path(FLAGS.logpath)
    params = dict(
        niter=FLAGS.niter,
        threshold=FLAGS.threshold,
        max_flow_err=FLAGS.maxflowerr,
    )

    ids = [fn.name.split("_label")[0] for fn in (root/dataset).glob("*_label*")]

    if len(ids) == 0:
        import warnings
        warnings.warn(f"{dataset} contains no data")

        return

    for img_n in tqdm(ids):
        out_file = root/dataset/f"{img_n}_output.tif"
        
        if FLAGS.use_cache and out_file.exists():
            label = tifffile.imread(out_file)

        else:
            pred = tifffile.imread(root/dataset/f"{img_n}_pred.tif")

            label = flow_to_mask(np.moveaxis(pred, 0, -1), **params)

            tifffile.imwrite(out_file, label.astype("uint16"))

        # optionally remove small cells
        label = np.stack([
            remove_small_instances(x, min_area=FLAGS.minsize, cleanup=True)
            for x in label
        ])

        if metric is None:
            metric = MultiLabelMetrics(label.shape[0])

        gt = tifffile.imread(root/dataset/f"{img_n}_label.tif")
        if dataset in ['livecell', 'ov']:
            gt = remove_small_instances(gt, min_area=100) # hack correct test dataset error

        metric.update(label, gt, sample_id=img_n)

    macro_results, micro_results = metric.compute(micros=True)
    grouped = micro_results.groupby('image_id')

    print("Macro metrics - mean")
    print(pd.DataFrame.from_records(macro_results).mean(axis=0))
    print("Macro metrics - max")
    mm = _keep_max(metric, micro_results).compute()
    print(pd.Series(mm))

    print("Micro metrics - mean:")
    print(grouped.mean().mean()[['accuracy', 'recall', 'f1', 'instance_dice']])
    print("Micro metrics - max:")
    print(grouped.max().mean()[['accuracy', 'recall', 'f1', 'instance_dice']])
    print()

    with open(root/dataset/f"metric.pkl", "wb") as f:
        pickle.dump(metric, f)


def main(_):
    p = Path(FLAGS.logpath)
    if FLAGS.dataset is None:
        datasets = [x.name for x in p.iterdir() if x.is_dir() and not x.name.startswith(".")]
    else:
        datasets = [FLAGS.dataset]

    for ds_name in datasets:
        print(f"============ {ds_name} ==========")

        _eval(ds_name)

if __name__ == "__main__":
    app.run(main)
