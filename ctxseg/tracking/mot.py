import logging
from typing import Sequence, Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from .kalman import KalmanFilter, KTracker, DummyKF

logger = logging.getLogger(__name__)

def _iou_loss(box_a, box_b):
    from ctxseg.segmentation.metrics import box_intersection
    its = box_intersection(box_a, box_b)
    areas_a = np.prod(box_a[2:] - box_a[:2], axis = 1)
    areas_b = np.prod(box_b[2:] - box_b[:2], axis = 1)
    ious = its / (areas_a[:, None] + areas_b - its + 1e-8)

    return 1 - ious


class MOTTracker:
    def __init__(
            self, 
            *,
            score_threshold: float, 
            cost_threshold: float, 
            max_time_lost:int=0, 
            initiation_score: float|None=None,
            score_threshold_secondary:float|None = None, 
            cost_threshold_secondary:float|None=None, 
            cost_fn:Callable|None=None, 
            kf: KalmanFilter|None=None
        ):
        """ MOT tracker
        Args:
            score_threshold: min score to be tracked
            cost_threshold: max cost to be linked in
            max_time_lost: max loss frames 
            initiation_score: min score to initialize new tracks from unlinked detections, default is same as score_threshold
            score_threshold_secondary: if provided, performe a secondary stage linking 
            cost_threshold_secondary: if provided use as the cost threshold for secondary stage linking
            cost_fn:callable: cost function, default to IOU loss.
            kf: KalmanFilter: if provided use a KalmanFilter to track the state of the objects
        """
        self.score_threshold = score_threshold
        self.cost_threshold = cost_threshold
        self.initiation_score = initiation_score or score_threshold
        self.score_threshold_secondary = score_threshold_secondary
        self.cost_threshold_secondary = cost_threshold_secondary or cost_threshold
        self.max_time_lost = max_time_lost
        self.kf = kf or DummyKF()
        self.cost_fn = cost_fn
        self.tracks = []
        self.cur_frame_id = 0

        if score_threshold_secondary is not None:
            assert score_threshold_secondary < score_threshold


    def _tracker_from_dets(self, dets:Sequence, frame_id:int):
        return [
            KTracker(
                init_obs = det,
                frame_id = frame_id,
                kf = self.kf, 
                metadata=det,
            ) for det in dets
        ]
    

    def _assign(self, tracks, dets, threshold):
        cur_state = [ t.predict()[0] for t in tracks ]
        next_obs = [ t.obs for t in dets ]

        if self.cost_fn is None:
            box_a = np.array([s[0].bbox for s in cur_state]).reshape(-1, 4)
            box_b = np.array([s.bbox for s in next_obs]).reshape(-1, 4)
            cost_matrix = _iou_loss(box_a, box_b)
        else:
            cost_matrix = self.cost_fn(cur_state, next_obs)

        row_inds, col_inds = set(), set()
        new_tracked = []
        for row_ind, col_ind  in zip( * linear_sum_assignment(cost_matrix) ):
            if cost_matrix[row_ind, col_ind] < threshold:
                row_inds.add(row_ind)
                col_inds.add(col_ind)
                track = tracks[row_ind]
                det = dets[col_ind]
                track.update(det)            
                new_tracked.append(track)
        
        row_inds, col_inds = set(row_inds), set(col_inds)
        remaining_tracks = [t for k, t in enumerate(tracks) if k not in row_inds]
        remaining_dets = [d for k, d in enumerate(dets) if k not in col_inds]

        return new_tracked, remaining_tracks, remaining_dets

    @property
    def tracked(self):
        return [t for t in self.tracks if t.state == 'tracked']
    
    @property
    def lost(self):
        return [t for t in self.tracks if t.state == 'lost']

    @property
    def stopped(self):
        return [t for t in self.tracks if t.state == 'stopped']
    

    def initialize(self, dets: Sequence):
        """initialize the tracker. All detections will be used for initialize tracks. Score thresholds 
        are ignored.

        Args:
            dets: detection objects.
        """
        assert len(self.tracks) == 0

        for track in dets: 
            track.initialize()
            self.tracks.append(track)
        
        self.cur_frame_id = 1

        logger.info(
            f"Initialize tracker with {len(dets)} new tracks."
        )


    def update(self, dets: Sequence) -> None:
        """Update the tracker with one frame

        Args:
            dets: new detection objects, required fields are 'bbox' and 'score'
        """
        detections = self._tracker_from_dets(dets, self.cur_frame_id)

        logger.info(
            f"processing frame {self.cur_frame_id}: {len(dets)} new detections."
        )

        # First association, with high score detection boxes
        active_tracks = [ track for track in self.tracks if track.state in ['tracked', 'lost'] ]
        primary_dets = [ d for d in detections if d.obs.score >= self.score_threshold ]
        _, remaining_tracks, remaining_dets = self._assign(
            active_tracks,
            primary_dets,
            threshold=self.cost_threshold,
        )

        # Second association, with low score detection boxes
        if self.score_threshold_secondary is not None:
            secondary_dets = [ 
                d for d in detections 
                if self.score_threshold_secondary <= d.obs.score < self.score_threshold
            ]
            _, remaining_tracks, remaining_dets_secondary = self._assign(
                [ track for track in remaining_tracks if track.state == 'tracked' ],
                secondary_dets,
                threshold=self.cost_threshold_secondary,
            )
            remaining_dets += remaining_dets_secondary

        for track in remaining_tracks: track.state = 'lost'

        # removed tracks lost for too long
        for track in self.tracks:
            if track.state == 'lost':
                if (self.cur_frame_id - track.frame_id > self.max_time_lost):
                    track.state = 'stopped'

        # new tracks
        for track in remaining_dets: 
            if track.obs.score > self.initiation_score:
                track.initialize()
                self.tracks.append(track)
        

        self.cur_frame_id += 1