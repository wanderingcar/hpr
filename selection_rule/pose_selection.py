"""Selection of one pose from an ordered list of candidates per query, from the current image and earlier ones. NumPy only.

The score of a candidate is gamma * log(o + r) - log(d). The landmark overlap o = k / sqrt(n * M) comes from the
image, and d is the median distance to the positions predicted from the last selected centers.
"""
from pathlib import Path
import json

import numpy as np


def landmark_overlap(k, n, matched):
    """Geometric mean of k/n and k/matched, the matched shares of the predicted and of the matched landmarks."""
    return np.asarray(k)/np.sqrt(np.maximum(n, 1.)*max(matched, 1))


def abscissa(times, now):
    """Seconds since the first stored entry, or observation order if any time is missing."""
    if now is None or any(t is None for t in times):
        n = len(times)
        return np.arange(n, dtype=np.float64), float(n)
    t0 = times[0]
    return np.array([(t - t0) / 1e9 for t in times], np.float64), (now - t0) / 1e9


def predictions(pos, times, now):
    """Constant-velocity predictions of the current position from all pairs of stored entries."""
    a = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    x, xn = abscissa(times, now)
    preds = [a[j] + (xn - x[j]) / (x[j] - x[i]) * (a[j] - a[i])
             for i in range(len(a)) for j in range(i + 1, len(a)) if x[j] != x[i]]
    return np.array([p for p in preds if np.isfinite(p).all()]).reshape(-1, 3)


def history_distance(pos, times, now, centers):
    """Median distance of each center to the predictions, or None if there is no prediction."""
    preds = predictions(pos, times, now) if len(pos) > 1 else []
    if not len(preds):
        return None
    return np.median(np.linalg.norm(centers[:, None, :] - preds[None, :, :], axis=2), axis=1)


class HPR:
    """Selection rule for one sequence of queries. Create a new object for every sequence."""

    def __init__(self):
        m = json.loads(Path(__file__).with_name("model.json").read_text())
        self.gamma, self.r = m["gamma"], m["r"]
        self.length, self.floor = m["history_size"], m["distance_floor_m"]
        self.pos, self.times = [], []

    def terms(self, k, n, matched, distance):
        """Image and history terms. Their sum is the score. Without predictions the history term is zero."""
        image = self.gamma * np.log(landmark_overlap(k, n, matched) + self.r)
        if distance is None:
            return image, np.zeros(len(image))
        return image, -np.log(np.maximum(distance, self.floor))

    def choose(self, centers, k, n, matched, time_ns=None):
        """Return the zero-based index of the selected pose, or None for an empty list.

        k and n are counts per candidate, matched is the count M of the query. The selected center
        enters the list of previous outputs as given.
        """
        integer = lambda x: isinstance(x, (int, np.integer)) and not isinstance(x, bool)
        if not integer(matched) or matched < 0:
            raise ValueError("matched must be a non-negative integer")
        if time_ns is not None and not integer(time_ns):
            raise ValueError("time_ns must be an integer number of nanoseconds")
        c = np.asarray(centers, dtype=np.float64)
        k, n = np.asarray(k), np.asarray(n)
        if not len(c):
            if len(k) or len(n):
                raise ValueError("Empty candidate list requires empty count arrays")
            return None
        if c.shape != (len(c), 3) or k.shape != (len(c),) or n.shape != k.shape:
            raise ValueError("Expected one center (x, y, z), one k and one n per candidate")
        if not np.isfinite(c).all() or not (np.isfinite(k).all() and np.isfinite(n).all()):
            raise ValueError("Non-finite center or count")
        if (k < 0).any() or (k > n).any() or (k > matched).any() or any((x != np.floor(x)).any() for x in (k, n)):
            raise ValueError("Expected integer counts with 0 <= k <= n and k <= matched")
        t = None if time_ns is None else int(time_ns)
        if self.times and (t is None) != (self.times[-1] is None):
            raise ValueError("Do not mix queries with and without time_ns in one sequence")
        if t is not None and self.times and t <= self.times[-1]:
            raise ValueError("Use time_ns=None throughout a sequence with repeated or unordered times")
        image, history = self.terms(k, n, matched, history_distance(self.pos, self.times, t, c))
        best = int(np.argmax(image + history))
        self.pos.append(c[best].copy())
        self.times.append(t)
        del self.pos[:-self.length], self.times[:-self.length]
        return best


if __name__ == "__main__":
    demo = HPR()
    assert demo.choose([], [], [], 0) is None and not demo.pos
    for t in range(5):
        assert demo.choose([[t, 0, 0], [100, 0, 0]], [10, 9], [100, 100], 40, t * 10**9) == 0
    # The second candidate continues the motion and wins with a lower landmark overlap.
    assert demo.choose([[100, 0, 0], [5.1, 0, 0]], [10, 9], [100, 100], 40, 5 * 10**9) == 1
    assert len(demo.pos) == 5 and np.allclose(demo.pos[-1], [5.1, 0, 0])
    # With fewer than two stored centers only the image term counts. It prefers the larger landmark overlap.
    assert HPR().choose([[0, 0, 0], [1, 1, 1]], [30, 20], [900, 100], 50) == 1
    # Ties go to the first candidate, also without any match.
    assert HPR().choose([[0, 0, 0], [1, 1, 1]], [0, 0], [0, 7], 0) == 0
    # Invalid input raises an error and leaves the list of previous outputs unchanged.
    for matched, time in ((40.5, None), (float("nan"), None), (None, None), (-1, None), (40, 6.), (40, None), (40, 4 * 10**9)):
        try:
            demo.choose([[0, 0, 0]], [10], [100], matched, time)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    assert len(demo.pos) == 5 and np.allclose(demo.pos[-1], [5.1, 0, 0])
    print("HPR synthetic tests passed")
