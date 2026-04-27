from typing import Any, Protocol, Sequence
from types import SimpleNamespace

import numpy as np

class KalmanFilter(Protocol):
    """KalmanFilter Protocol definition"""

    def initiate(self, measurement: Any) -> tuple[Any, Any]:
        """Create track from unassociated measurement.

        Args:
            measurement : data in measurement space

        Returns:
            mean: Unobserved velocities are initialized to 0 mean.
            cov: covariance matrix (8x8 dimensional) of the new track.

        """
        ...

    def predict(self, mean: Any, covariance: Any) -> tuple[Any, Any]:
        """Run Kalman filter prediction step.

        Args:
            mean : mean vector of the object state at the previous time step.
            covariance : The covariance matrix of the object state at the
                previous time step.

        Returns:
            mean: the mean vector of the predicted state
            cov: the covariance matrix of the predicted
        """
        ...

    def update(
        self, mean: Any, covariance: Any, measurement: Any
    ) -> tuple[Any, Any]:
        """Run Kalman filter correction step.

        Args:
            mean :  The predicted state's mean vector.
            covariance : The state's covariance matrix.
            measurement : The measurement vector

        Returns:
            mean: mean vector of the measurement-corrected state distribution.
            cov: covariance matrix of the measurement-corrected state distribution.
        """
        ...


class DummyKF(KalmanFilter):
    """ Dummy Kalman Filter without any error estimation"""

    def initiate(self, measurement: Any):
        return measurement, np.empty([])

    def predict(self, mean, covariance):
        return mean, covariance

    def update(self, mean, covariance, measurement):
        return measurement, covariance


class KTracker:
    """A stateful KalmanFilter tracker"""

    _count = -1

    @classmethod
    def next_id(cls):
        cls._count += 1
        return cls._count

    @property
    def mean(self):
        try:
            return self.state.copy()
        except AttributeError:
            return None

    @property
    def cov(self):
        try:
            return self._cov.copy()
        except AttributeError:
            return None


    def __repr__(self):
        if self.state == "uninitialized":
            return f"KT_U_{self.frame_id}"
        else:
            return f"KT_{self.track_id}_({self.start_frame}-{self.frame_id})"
    

    @property
    def frame_id(self)->int:
        return self._data.frame_id
    
    @property
    def obs(self)->Any:
        return self._data.obs
    
    @property
    def start_frame(self)->int:
        return self.history[0].frame_id

    def __init__(
        self, init_obs: Any, frame_id: int, kf: KalmanFilter, *, metadata: Any = None,
    ):
        """constructor

        Args:
            init_obs: initial measurement space data
            frame_id: the frame number
            kf: a Kalman Filter

        Keyword Args:
            data: additional data of the observation that will be store
        """
        self._data = metadata or SimpleNamespace()
        self._data.frame_id = frame_id
        self._data.obs = init_obs
        self._kf = kf
        self.tracklet_len = 0
        self.state = "uninitialized"


    def predict(self):
        """Kalman filter prediction"""
        return self._kf.predict(self._kf_mean, self._kf_cov)


    def initialize(self):
        """Initialze the track, so that it has a track id and a history object"""
        self.track_id = self.next_id()
        self.state = "tracked"

        self._kf_mean, self._kf_cov = self._kf.initiate(self.obs)

        self.history = [ self._data ]


    def update(self, new_track: "KTracker"):
        """Kalman filter update step

        new_track: the new observation
        """
        self._kf_mean, self._kf_cov = self._kf.update(
            self._kf_mean, self._kf_cov, new_track.obs
        )

        self._data = new_track._data

        self.tracklet_len += 1

        self.state = "tracked"

        self.history.append(self._data)


    def new_id(self):
        self.track_id = self.next_id()
