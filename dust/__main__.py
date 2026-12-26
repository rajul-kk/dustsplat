"""Dry run on the Perseus cloud: python -m dust [--k 1800] [--seed 0] [--control] [--out runs/dust.json]

--control shuffles distances among the fitted stars only; hidden stars are still scored at their true distances.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import data, model, score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=int, default=1800)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--control", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/dust.json"))
    a = p.parse_args()
    torch.set_num_threads(4)
    start = time.time()
    stars = data.load(data.fetch())
    train, val, test = data.split(len(stars["ext"]))
    if a.control:
        i = np.flatnonzero(train)
        j = np.random.default_rng(a.seed).permutation(i)
        for key in ("dist", "dist_err"):
            stars[key][i] = stars[key][j]
    m = model.fit(stars, train, a.k, seed=a.seed)
    ours, near = model.predict(m, stars), score.nearest_stars(stars, train, val)
    result = dict(k=a.k, seed=a.seed, control=a.control, stars=len(train), hidden=int(test.sum()),
                  validation=score.score(ours, stars, val), ours=score.score(ours, stars, test),
                  nearest_stars=score.score(near, stars, test), published_map=score.score(stars["map_ext"], stars, test),
                  versus_published=score.gain(ours, stars["map_ext"], stars, test),
                  versus_published_near=score.gain(ours, stars["map_ext"], stars, test & (stars["dist"] < score.NEAR)),
                  hidden_near=int((test & (stars["dist"] < score.NEAR)).sum()), seconds=round(time.time() - start))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    torch.save(m.state_dict(), a.out.with_suffix(".pt"))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
