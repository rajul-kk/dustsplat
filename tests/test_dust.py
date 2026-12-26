"""Checks on the dust model and loader, on made-up data: python -m pytest tests"""
import numpy as np
import torch

from dust import data as stars_io
from dust import model as dust
from dust.data import split


def sky(n, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.uniform(100, 900, n)
    return dict(u=rng.uniform(-.03, .03, n), v=rng.uniform(-.03, .03, n), dist=d, dist_err=.03 * d,
                ext_err=np.full(n, .01))


def test_extinction_matches_numerical_integral():
    """The closed form equals the summed dust density, averaged over the star's distance error."""
    stars = sky(40)
    m = dust.Dust(stars, np.ones(40, bool), 3, 0)
    with torch.no_grad():
        m.log_inv_width[:] = -np.log(.03)
        m.u[:], m.v[:] = 0, 0
        m.log_dist[:] = torch.log(torch.tensor([200., 450., 700.]))
    column = torch.nn.functional.softplus(m.raw_column).detach().numpy()
    mu, depth = m.log_dist.exp().detach().numpy(), m.log_depth.exp().detach().numpy()
    r, draws = np.arange(-500, 1500, 1.), np.random.default_rng(1).normal(size=4000)
    density = (column / depth / np.sqrt(2 * np.pi) * np.exp(-.5 * ((r[:, None] - mu) / depth) ** 2)).sum(1)
    cumulative = np.cumsum(density)
    want = [np.exp(-.5 * (u * u + v * v) / .03 ** 2) * np.interp(d + e * draws, r, cumulative).mean()
            for u, v, d, e in zip(stars["u"], stars["v"], stars["dist"], stars["dist_err"])]
    assert np.allclose(dust.predict(m, stars), want, atol=.02 * column.sum())


def test_fetched_rows_keep_their_values(tmp_path, monkeypatch):
    """The remote table is big-endian; joining and saving blocks must not scramble it."""
    row = np.zeros(4, stars_io.ROW)
    row["lon"], row["lat"], row["parallax"], row["ext"] = np.radians(160), np.radians(-20), 1 / 300, .4
    monkeypatch.setattr(stars_io, "read_rows", lambda start, count: row)
    for _ in range(2):  # downloaded, then reused from disk
        stars = stars_io.load(stars_io.fetch(tmp_path / "x.npy"))
        assert np.allclose(stars["dist"], 300) and np.allclose(stars["ext"], .4) and len(stars["ext"]) == 64


def test_planted_cloud_is_recovered_at_its_distance():
    stars = sky(3000)
    r2 = (stars["u"] ** 2 + stars["v"] ** 2) / .015 ** 2
    stars["ext"] = np.exp(-r2 / 2) * (stars["dist"] > 400) + np.random.default_rng(2).normal(0, .01, 3000)
    train, _, test = split(3000)
    m = dust.fit(stars, train, k=100, steps=400, batch=800)
    assert np.median(abs(dust.predict(m, stars) - stars["ext"])[test]) < .03
    line = dict(u=np.zeros(3), v=np.zeros(3), dist=np.array([300., 400., 500.]), dist_err=np.ones(3))
    before, _, after = dust.predict(m, line)
    assert before < .25 and after > .75
