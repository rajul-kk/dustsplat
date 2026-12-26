# dustsplat: design, dry runs and gates

Gaussians predict hidden stars better than the published map (Edenhofer et al., arXiv 2308.01295), including in
depth.

This is the claim to test; no gate is registered yet. The bars below are accepted by the owner as starting points and
confirmed after each dry run. Diagram: [design.html](design.html).

## Components

| Part | Dust | State |
| --- | --- | --- |
| Fetch and check | `dust/data.py`: byte ranges of the catalogue, Perseus only | built |
| Core | `dust/model.py`: dimming in closed form, distance error included | built |
| Refine | same file: outlier-tolerant fit | built |
| Score | `dust/score.py`: hidden stars, nearest-star rival, published map, interval | built |
| Scale | sky index, tiles, stitching | planned |
| Trust | error bars from repeated fits | planned |
| Product | map file, lookup, viewer, cloud list | planned |

## Gaussian machinery

The usual splatting renderer sorts opaque blobs front to back. Here contributions add up along a line, so each blob's
effect has a formula and nothing is sampled along rays. PyTorch supplies gradients.

|  | Dust, now | Dust, planned |
| --- | --- | --- |
| Blob | ellipse on the sky, separate depth width, amount | tilted 3D ellipsoid |
| Adds up as | column x sky falloff x erf(depth) | same, depth centre shifts with sky offset |
| Count | 1,800, fixed | split where error stays high, drop empty ones |
| Start | random, in front of stars | same, plus a smooth foreground layer |

## Dry runs (`runs/*.json`)

| Dust, 6,078 hidden stars, Perseus | Median error, all | Nearer than 400 pc |
|---|---|---|
| Gaussians, seeds 0 / 1 / 2 | 0.0270 / 0.0271 / 0.0267 | 0.0221 / 0.0213 / 0.0210 |
| Published map (Edenhofer et al.) | 0.0286 | 0.0205 |
| Nearest stars | 0.0315 | 0.0297 |
| Control: fitted stars' distances shuffled | 0.0291 | 0.0498 |

- Overall the Gaussians beat the published map in all three seeds (seed 0: -0.0016, 95% interval -0.0024 to -0.0007).
- The overall error barely tests depth: shuffling distances costs 8%. Near stars (715 hidden) do test it: the same
  shuffle more than doubles their error. There the published map is 2 to 8% ahead, but every seed's interval includes
  zero, so this sample cannot separate them.
- The published map was made from this catalogue, so it has probably seen the hidden stars; it also covers the whole
  sky with one setting, while ours was tuned on this window.

## Dry run and gate procedure

Each gate runs in this order: tests, dry run, owner sets the bar, registration committed, one run, scripted verdict.
A dry run on development data must give:
1. Noise: three seeds, plus the interval on the same average the bar uses.
2. Cost: time and peak memory on a slice, then scaled up. Kaggle runs first prove they match this computer.
3. Proof the bar can fail: a control or today's version fails it.

Perseus is development data: settings were tuned on it.

| Gate | Question | Data | Proposed bar | Why it can fail |
|---|---|---|---|---|
| D1 depth | Is depth at least as good as the published map? | New clouds until at least 3,000 near hidden stars; settings frozen | mean of three seeds: near-star interval ends below +5% of the published error, and overall error 3% lower. Valid only if the shuffled control is at least 50% worse on near stars | Perseus today ends at +15 to +19% |
| D2 general | Does it hold without tuning? | Three more windows, one of them empty sky | overall error 3% or more below the published map in at least two, none worse by 3% | one window's tuning may not carry over |
| D3 scale | Do tiles join? | About 1,000 square degrees | error at tile edges within 5% of tile centres | each tile is fitted alone |
| D4 trust | Are the error bars honest? | Hidden stars and planted clouds | 90% bars hold 85 to 95% of stars, near and far | repeated fits often come out too sure |

A failed gate is recorded, not rerun.

Lints checked: like is compared with like, same stars and same scoring (A4); units and geometry are fixed once
and tested (A3, A23); logic sits in the packages (A6, A7, A8); cost is measured again at scale (A10); downloads fail
loudly (A13); tiles are separate jobs that can resume (A16, A17); Kaggle proves parity first (A18); numbers here come
from `runs/` (A25, A37); gated files are loaded before registration (A26); noise uses the bar's own average (A31).

## Route to a finished product

| Step | Dust map |
| --- | --- |
| 1 | command that maps one cloud, with its score |
| 2 | stitched map, lookup command |
| 3 | error bars on every value |
| 4 | viewer, cloud list, public release |

Steps are released by D1 and D2, then D3, then D4, then the owner.

| If this fails | The product becomes |
|---|---|
| D1 | a dust map for total dimming, with no claim about depth |
| D2 or D3 | maps of single named clouds, not the sky |
| D4 | no error bars shown; every result marked unverified |

## Known limits
- The dust fetcher knows only the Perseus rows. A sky index is the first scaling task.
- One window of 70 square degrees took 110 s with three running at once. About 620 windows cover the sky, so roughly
  19 hours at that rate; the crowded Milky Way plane will be slower. The dust plan needs no GPU.
- The star catalogue (Zenodo 10658339) is CC-BY 4.0.
