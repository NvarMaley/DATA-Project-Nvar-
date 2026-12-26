"""Synthetic Heston PINN training only. The separate evaluation set is never read.

Inputs are physical (S/K, variance, years to expiry). The output is call price
divided by K. The one-year horizon makes the dimensionless PDE scale one year.
OpenAI Codex assisted with implementation.
"""
import argparse
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn

K, KAPPA, THETA, XI, RHO, R, Q = 100., 2., .04, .3, -.7, .03, .015
SEEDS = (571201, 571202, 571203)
ARMS = ('data', 'boundary', 'pde0.1', 'pde1', 'pde10')
WEIGHTS = (0., 0., .1, 1., 10.)
BATCHES = dict(supervised=1024, interior=4096, terminal=1024, boundary=1024)
COLUMNS = ('step', 'lr', 'data', 'terminal', 'left', 'right', 'interior',
           'zero', 'upper', 'total', 'grad_norm', 'grad_data', 'grad_terminal',
           'grad_boundary', 'grad_pde', 'val_mse', 'seconds')


class Call(nn.Module):
    """Autograd differentiates through the affine transform, including mixed terms."""
    def __init__(self):
        super().__init__()
        layers = []
        for dim in (3, 128, 128, 128):
            layers.extend((nn.Linear(dim, 128), nn.Tanh()))
        self.net = nn.Sequential(*layers, nn.Linear(128, 1))
        self.register_buffer('scale', torch.tensor([.5, 4., 2.]), persistent=False)

    def forward(self, points):
        return self.net(points * self.scale - 1.).squeeze(-1)


def _diff(y, points, create_graph=True):
    if y.requires_grad:
        value, = torch.autograd.grad(y.sum(), points, create_graph=create_graph,
                                     retain_graph=True, allow_unused=True)
        if value is not None:
            return value
    return torch.zeros_like(points)


def residual(model, points):
    """f_tau - Lf for independent scalar outputs. No artificial variance floor.

    At v=0 the mixed and pure second derivatives vanish from the equation.
    At v=.5 impose the same continuation PDE, not an infinite-variance price.
    """
    with torch.enable_grad():
        p = points if points.requires_grad else points.detach().requires_grad_(True)
        x, v, _ = p.unbind(1)
        f = model(p).reshape(-1)
        fx, fv, ft = _diff(f, p).unbind(1)
        fxx, fxv, _ = _diff(fx, p).unbind(1)
        fvv = _diff(fv, p)[:, 1]
        return (ft + R*f - (R-Q)*x*fx - KAPPA*(THETA-v)*fv
                - .5*v*(x.square()*fxx + 2*RHO*XI*x*fxv + XI**2*fvv))


def load_model(path):
    """Restore the minimum validation MSE checkpoint without object deserialisation."""
    with torch.random.fork_rng(devices=[]):
        model = Call().float()
    with np.load(path, allow_pickle=False) as z:
        state = {key: torch.from_numpy(z[key]) for key in model.state_dict()}
    if any(not v.isfinite().all() for v in state.values()):
        raise ValueError('Nonfinite checkpoint')
    model.load_state_dict(state)
    return model.eval()


def _dataset(raw):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        if (not {'train_x', 'train_y', 'val_x', 'val_y'}.issubset(z.files)
                or any(not k.startswith(('train_', 'val_')) and k != 'meta' for k in z.files)):
            raise ValueError('Only training and validation arrays are allowed')
        pairs = []
        for prefix in ('train', 'val'):
            x = torch.tensor(z[prefix+'_x'], dtype=torch.float32)
            y = torch.tensor(z[prefix+'_y'], dtype=torch.float32)
            if (not len(x) or x.shape != (len(x), 3) or y.shape != (len(x),)
                    or not torch.isfinite(y).all() or not torch.isfinite(x).all()
                    or (x < 0).any() or (x > torch.tensor([4., .5, 1.])).any()):
                raise ValueError('Invalid data shape, domain or finite values')
            pairs.append((x, y))
    key = lambda a: {tuple(row) for row in a.tolist()}
    if key(pairs[0][0]) & key(pairs[1][0]):
        raise ValueError('Training and validation states overlap at model precision')
    return (*pairs[0], *pairs[1])


def _points(size, rng):
    # Strictly interior float32 points. Replace one coordinate on each face.
    points = torch.randint(1, 2**24, (size, 3), generator=rng).float() / 2**24
    return points * torch.tensor([4., .5, 1.])


def _terms(model, x, y, arm, rng):
    """Common random numbers within each seed. No PDE graph for zero weight."""
    idx = torch.randint(len(x), (BATCHES['supervised'],), generator=rng[0])
    parts = dict(data=(model(x[idx])-y[idx]).square().mean())
    terms = dict(parts)
    if arm:
        terminal = _points(BATCHES['terminal'], rng[1])
        terminal[:, 2] = 0.
        target = torch.relu(terminal[:, 0]-1.)
        parts['terminal'] = (model(terminal)-target).square().mean()
        n = BATCHES['boundary']//4
        left, right, zero, upper = _points(4*n, rng[2]).chunk(4)
        left[:, 0], right[:, 0] = 0., 4.
        t = right[:, 2]
        asymptote = 4*torch.exp(-Q*t)-torch.exp(-R*t)
        parts['left'] = model(left).square().mean()
        parts['right'] = (model(right)-asymptote).square().mean()
        terms.update(terminal=parts['terminal'], boundary=(parts['left']+parts['right'])/2)
        if WEIGHTS[arm]:
            zero[:, 1], upper[:, 1] = 0., .5
            interior = _points(BATCHES['interior'], rng[3])
            err = residual(model, torch.cat([interior, zero, upper])).square()
            a, b, c = err.split([len(interior), n, n])
            parts.update(interior=a.mean(), zero=b.mean(), upper=c.mean())
            terms['pde'] = parts['interior'] + (parts['zero']+parts['upper'])/2
    total = sum(value*(WEIGHTS[arm] if k == 'pde' else 1.) for k, value in terms.items())
    return parts, terms, total


def _norm(grads):
    return torch.sqrt(sum(g.detach().double().square().sum() for g in grads)).item()


def train(job, data, steps, out, threads):
    if job not in range(15) or steps < 1 or threads < 1:
        raise ValueError('Invalid job or resource count')
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    wall, cpu = time.perf_counter(), time.process_time()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    seed, arm = SEEDS[job//5], job%5
    torch.manual_seed(seed)
    raw = Path(data).read_bytes()
    x, y, vx, vy = _dataset(raw)
    model = Call().float()
    rng = [torch.Generator().manual_seed(10*seed+i) for i in range(4)]
    opt = torch.optim.Adam(model.parameters(), lr=1.e-3)
    history = np.full((steps, len(COLUMNS)), np.nan)
    best = float('inf')
    for step in range(1, steps+1):
        lr = 1.e-5 + .5*.00099*(1+math.cos(math.pi*(step-1)/max(steps-1, 1)))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        parts, terms, total = _terms(model, x, y, arm, rng)
        check = step % 25 == 0 or step == steps
        log = dict(step=step, lr=lr, total=total.item(), **{k:v.item() for k,v in parts.items()})
        if check:
            for name, value in terms.items():
                grads = torch.autograd.grad(value, tuple(model.parameters()), retain_graph=True)
                log['grad_'+name] = _norm(grads)
        total.backward()
        log['grad_norm'] = _norm(p.grad for p in model.parameters())
        opt.step()
        if check:
            with torch.no_grad():
                pred = torch.cat([model(batch) for batch in vx.split(4096)])
                val = (pred.double()-vy.double()).square().mean().item()
            log['val_mse'] = val
            if val < best:
                best, best_step = val, step
                weights = {k:v.numpy().copy() for k,v in model.state_dict().items()}
        log['seconds'] = time.perf_counter()-wall
        if not all(math.isfinite(v) for v in log.values()):
            raise ArithmeticError(f'Nonfinite training diagnostic at step {step}')
        history[step-1] = [log.get(k, np.nan) for k in COLUMNS]
        if check:
            print(json.dumps(dict(job=job, steps=steps, best_step=best_step, **log)), flush=True)
    meta = dict(job=job, seed=seed, arm=ARMS[arm], weight=WEIGHTS[arm], steps=steps,
                threads=threads, best_step=best_step, best_val_mse=best,
                seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                (2**20 if sys.platform == 'darwin' else 1024),
                data_sha256=hashlib.sha256(raw).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                platform=sys.platform, batches=BATCHES.copy(), train_count=len(x), val_count=len(vx))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent) as temp:
        np.savez_compressed(temp, meta=json.dumps(meta, sort_keys=True, allow_nan=False),
                            columns=np.array(COLUMNS), history=history, **weights)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, out)
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=int, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=1)
    train(**vars(parser.parse_args()))
