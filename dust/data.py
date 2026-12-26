"""Star catalogue (Zenodo 10658339, CC-BY 4.0): fetch a sky window by byte range, load it, split it."""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

URL = "https://zenodo.org/api/records/10658339/files/stellar_extinction_catalog.fits/content"
HEADER = 14400  # bytes before the first row: a 2,880-byte primary header and an 11,520-byte table header
FIELDS = ["lon", "lat", "parallax", "parallax_err", "ext", "ext_err", "map_ext"]
ROW = np.dtype([("id", ">i8")] + [(f, ">f4") for f in FIELDS] + [("rest", ">f4", 27)])
# The catalogue is ordered by sky tile; these rows cover the Perseus window.
PERSEUS_ROWS = [(28_900_000, 29_250_000), (30_850_000, 31_100_000), (45_600_000, 45_800_000)]
WINDOW = dict(lon=(158, 165), lat=(-25, -15), max_pc=1000)
FILE = Path(__file__).parents[1] / "data/dust/perseus.npy"


def read_rows(start, count, tries=4):
    """Rows [start, start+count) of the remote table."""
    span = f"bytes={HEADER + start * ROW.itemsize}-{HEADER + (start + count) * ROW.itemsize - 1}"
    for attempt in range(tries):
        r = requests.get(URL, headers={"Range": span}, timeout=90)
        if r.status_code == 206 and len(r.content) == count * ROW.itemsize:
            return np.frombuffer(r.content, ROW)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"rows {start}: HTTP {r.status_code}")


def fetch(path=FILE, step=50_000):
    """Download the Perseus rows once; later calls reuse the file."""
    if not path.exists():
        starts = [s for a, b in PERSEUS_ROWS for s in range(a, b, step)]
        with ThreadPoolExecutor(6) as pool:
            rows = np.concatenate(list(pool.map(lambda s: read_rows(s, step), starts)))
        lon, lat = np.degrees(rows["lon"]), np.degrees(rows["lat"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, rows[(lon > 154) & (lon < 165) & (lat > -26) & (lat < -13)])
    return np.load(path)


def load(rows, window=WINDOW):
    """Stars in the window: sky offsets u, v (radians), distance and its error (pc), extinction, published map value."""
    lon, lat = np.degrees(rows["lon"].astype(float)), np.degrees(rows["lat"].astype(float))
    par, par_err = rows["parallax"].astype(float), rows["parallax_err"].astype(float)
    dist = 1 / par  # parallax is stored in arcseconds
    (l0, l1), (b0, b1) = window["lon"], window["lat"]
    ok = (lon > l0) & (lon < l1) & (lat > b0) & (lat < b1) & (dist < window["max_pc"])
    u = np.radians(lon - (l0 + l1) / 2) * np.cos(np.radians(lat))
    v = np.radians(lat - (b0 + b1) / 2)
    cols = dict(u=u, v=v, dist=dist, dist_err=dist * par_err / par,
                ext=rows["ext"].astype(float), ext_err=rows["ext_err"].astype(float),
                map_ext=rows["map_ext"].astype(float))
    return {k: a[ok] for k, a in cols.items()}


def split(n, seed=7):
    """Fixed masks: 70% train, 10% validation, 20% hidden test stars."""
    r = np.random.default_rng(seed).random(n)
    return r < .7, (r >= .7) & (r < .8), r >= .8
