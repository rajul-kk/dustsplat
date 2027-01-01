# dustsplat: a 3D Milky Way dust map made of Gaussians

Fits 3D Gaussians of dust to the measured distance and dimming of stars, and scores them on hidden stars.

One cloud (Perseus) works. Overall error on hidden stars is 0.027, against 0.029 for the published map; on near stars,
the real test of depth, the two cannot be told apart yet. No gate has been run.

```
pip install -r requirements.txt
python -m pytest tests
python -m dust --out runs/dust_s0.json
python -m dust --control --out runs/dust_control.json
```

The Perseus stars (17 MB) are downloaded from Zenodo 10658339 (CC-BY 4.0) on the first run.

Design, results so far and planned gates: [DESIGN.md](DESIGN.md).

Licence: [BSD 3-Clause](LICENSE).
