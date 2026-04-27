import copy
from typing import Sequence

import numpy as np
from tqdm import tqdm

from ..segmentation.metrics import mask_intersection

def _pair_ious(rp_a, rp_b):
    to_areas = lambda dets: np.array([rp.area for rp in dets]).reshape(-1)

    its = mask_intersection(rp_a, rp_b)
    areas_f = to_areas(rp_a)
    areas_f1 = to_areas(rp_b)

    ious = its / (areas_f[:, None] + areas_f1 - its + 1e-8)

    return ious


def build_seq_graph(det_seqs):
    """Build a graph sequence [g1, g2...]. Each g is bipartite where edge weights == ious.

    Args: 
        det_seq: list of list of detections [ [r0, r1, ...] , [r0, r1, ...] ]
    """
    # iterate over neighboring frames
    graph = []
    for frame, dets in enumerate(det_seqs):
        for i, d in enumerate(dets): 
            d.frame, d.det_id = frame, i

    for det0, det1 in tqdm(zip(det_seqs[:-1], det_seqs[1:])):
        graph.append(_pair_ious(det0, det1))

    return graph

def find_best_sequence(det_seq, graph, threshold=0.5):
    """Given graph of all linked boxes, find the best sequence in the graph. The best sequence
    """
    best_score = -1
    best_seq = []

    max_paths_f = [ [d] for d in det_seq[-1] ]
    max_scores_f = [ d.score for d in det_seq[-1] ]
    ids_f = [ d.det_id for d in det_seq[-1] ]
    if len(max_paths_f) > 0:
        best_score = max_scores_f[0]
        best_seq = max_paths_f[0]

    for dets in det_seq[-2::-1]:
        max_paths, max_scores = [], []
        for det in dets:
            ious = graph[det.frame][det.det_id][ids_f]
            scores = np.where(ious > threshold, max_scores_f, 0)
            if np.any(scores > 0):
                prev_idx = np.argmax(scores)
                new_score = scores[prev_idx] + det.score
                new_path = [det] + max_paths_f[prev_idx]
            else:
                new_path = [det] 
                new_score = det.score

            if new_score > best_score:
                best_score, best_seq = new_score, new_path

            max_paths.append( new_path )
            max_scores.append( new_score )

        max_paths_f, max_scores_f = max_paths, max_scores
        ids_f = [ d[0].det_id for d in max_paths_f ]

    return best_seq


def supress_and_score(det_seq, best_seq, results, threshold):
    avg_score = sum([d.score for d in best_seq]) / len(best_seq)
    for det in best_seq:
        orig_dets = det_seq[det.frame]
        ious = _pair_ious([det], orig_dets)

        det = copy.copy(det)
        det.score = avg_score
        results[det.frame].append(det)
        
        det_seq[det.frame] = [d for d, iou in zip(orig_dets, ious[0]) if iou < threshold]


def seq_nms(det_seq:Sequence, *, link_iou_threshold = 0.5, supress_iou_threshold = 0.5) -> Sequence:
    """ rescore detections sequences
    Args:
        det_seq: detection objects [[frame0_cell0, frame0_cell1, ...], [frame1_cell0, frame1_cell1, ...], ...] Each 
            detection object has three required fields: 'score', 'bbox' and 'image'. 
    Returns:
        Rescored detection objects 
    """
    det_seq = copy.copy(det_seq)

    g = build_seq_graph(det_seq)

    results = [[] for _ in det_seq]

    n_dets = sum([len(dets) for dets in det_seq])
    with tqdm(total=n_dets) as bar:
        while n_dets > 0:
            best_seq = find_best_sequence(det_seq, g, threshold=link_iou_threshold)
            supress_and_score(det_seq, best_seq, results, threshold=supress_iou_threshold)

            prev_n_dets = n_dets
            n_dets = sum([len(dets) for dets in det_seq])
            bar.update(prev_n_dets - n_dets)

    return results
