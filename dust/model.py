"""Dust as Gaussians. A star's extinction is the dust column in front of it, in closed form with its distance error."""
import numpy as np
import torch
from torch.nn.functional import softplus

FLOOR = .03  # extra extinction scatter added to every catalogue error


class Dust(torch.nn.Module):
    """k Gaussians, started at random depths in front of training stars."""

    def __init__(self, stars, train, k, seed):
        super().__init__()
        rng = np.random.default_rng(seed)
        i = rng.choice(np.flatnonzero(train), k)
        width = np.exp(rng.uniform(np.log(.12), np.log(1.5), k))  # degrees
        jitter = lambda: np.radians(rng.normal(0, .1, k))
        p = lambda a: torch.nn.Parameter(torch.tensor(np.asarray(a), dtype=torch.float32))
        self.u, self.v = p(stars["u"][i] + jitter()), p(stars["v"][i] + jitter())
        self.log_dist = p(np.log(60 + rng.random(k) * (stars["dist"][i] - 60)))
        self.log_inv_width = p(-np.log(np.radians(np.c_[width, width])))
        self.shear = p(np.zeros(k))
        self.log_depth = p(np.log(rng.uniform(5, 30, k)))  # pc along the line of sight
        self.raw_column = p(np.log(np.expm1(75 / k * np.sqrt(.15 / width))))

    def forward(self, u, v, dist, dist_err):
        """Extinction to each star; pairs over 4 sigma apart on the sky are skipped."""
        def offsets(du, dv, scale, shear):
            x = du * scale[..., 0]
            return x, dv * scale[..., 1] + shear * x
        scale = self.log_inv_width.exp()
        with torch.no_grad():
            x, y = offsets(u[:, None] - self.u, v[:, None] - self.v, scale, self.shear)
            s, g = torch.nonzero(x * x + y * y < 16, as_tuple=True)
        x, y = offsets(u[s] - self.u[g], v[s] - self.v[g], scale[g], self.shear[g])
        depth = torch.sqrt(self.log_depth.exp()[g] ** 2 + dist_err[s] ** 2)
        behind = .5 * (1 + torch.erf((dist[s] - self.log_dist.exp()[g]) / depth / 2 ** .5))
        part = softplus(self.raw_column)[g] * torch.exp(-.5 * (x * x + y * y)) * behind
        return torch.zeros(len(u)).index_add(0, s, part)


def tensors(stars):
    return [torch.tensor(stars[k], dtype=torch.float32) for k in ("u", "v", "dist", "dist_err")]


def fit(stars, train, k=1800, steps=700, batch=1500, seed=0):
    """Fit the Gaussians to the training stars with an outlier-tolerant loss."""
    torch.manual_seed(seed)
    rng, idx, x = np.random.default_rng(seed + 1), np.flatnonzero(train), tensors(stars)
    ext = torch.tensor(stars["ext"], dtype=torch.float32)
    err = torch.tensor(np.hypot(stars["ext_err"], FLOOR), dtype=torch.float32)
    m = Dust(stars, train, k, seed)
    rates = {3e-4: [m.u, m.v], .006: [m.log_dist], .02: [m.log_inv_width, m.shear, m.log_depth], .03: [m.raw_column]}
    opt = torch.optim.Adam([{"params": p, "lr": lr} for lr, p in rates.items()])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 3e-5)
    for _ in range(steps):
        j = torch.tensor(rng.choice(idx, min(batch, len(idx))))
        r = (m(*(a[j] for a in x)) - ext[j]) / err[j]
        loss = torch.log1p(r * r / 4).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        decay.step()
    return m


@torch.no_grad()
def predict(m, stars, chunk=1500):
    x = tensors(stars)
    return torch.cat([m(*(a[i:i + chunk] for a in x)) for i in range(0, len(x[0]), chunk)]).numpy()
