"""Baselines and scores on hidden stars."""
import numpy as np
from scipy.spatial import cKDTree

from .model import FLOOR

NEAR = 400  # parsecs; stars this close sit in or before the Perseus dust, so they test its depth


def nearest_stars(stars, train, val):
    """Mean extinction of the nearest training stars; neighbour count and depth weight are picked on validation stars."""
    best = None
    for weight in (2, 4, 8, 16):
        x = np.c_[np.degrees(stars["u"]), np.degrees(stars["v"]), np.log(stars["dist"]) * weight]
        tree = cKDTree(x[train])
        for k in (5, 10, 20):
            guess = lambda m: stars["ext"][train][tree.query(x[m], k)[1]].mean(1)
            e = np.median(np.abs(guess(val) - stars["ext"][val]))
            if best is None or e < best[0]:
                best = (e, guess(np.ones(len(x), bool)))
    return best[1]


def score(pred, stars, mask):
    r = (pred - stars["ext"])[mask]
    z = r / np.hypot(stars["ext_err"], FLOOR)[mask]
    near = stars["dist"][mask] < NEAR
    return dict(median_error=float(np.median(abs(r))), rms=float(r.std()), chi2=float(np.minimum(z * z, 25).mean()),
                median_error_near=float(np.median(abs(r[near]))), median_error_far=float(np.median(abs(r[~near]))))


def gain(pred, other, stars, mask, draws=1000, seed=0):
    """Median error of pred minus other on the same stars, with a 95% bootstrap interval; negative favours pred."""
    a, b = (np.abs(p - stars["ext"])[mask] for p in (pred, other))
    rng = np.random.default_rng(seed)
    d = [np.median(a[i]) - np.median(b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(draws))]
    return dict(difference=float(np.median(a) - np.median(b)), low=float(np.percentile(d, 2.5)),
                high=float(np.percentile(d, 97.5)))
