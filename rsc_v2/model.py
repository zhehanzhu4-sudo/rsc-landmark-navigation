"""Coordinate learning, landmark recurrence and causal map updates."""
import math

import torch
from torch import nn


class Vision(nn.Module):
    """Learn a body-to-world transform using a bilinear feature expansion."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(8, 96), nn.SiLU(), nn.Linear(96, 64),
                                    nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, body, heading):
        c, s = heading.cos(), heading.sin()
        x, y = body.unbind(-1)
        return self.layers(torch.stack((x, y, c, s, x*c, x*s, y*c, y*s), -1))


def features(z, visible):
    """z [N,T,2]. Missing values and previous observations are strictly causal."""
    n, t = visible.shape
    steps = torch.arange(t, device=z.device)[None].expand(n, -1)
    idx = torch.where(visible, steps, -1)
    recent = idx.cummax(1).values
    prev = nn.functional.pad(recent[:, :-1], (1, 0), value=-1)
    first = torch.where(visible, steps, t).cummin(1).values
    rows = torch.arange(n, device=z.device)[:, None]
    valid = visible & (prev >= 0)
    obs = z * visible[..., None]
    delta = (obs - obs[rows, prev.clamp_min(0)]) * valid[..., None]
    offset = (obs - obs[rows, first.clamp_max(t-1)]) * valid[..., None]
    lag = ((steps-prev).clamp_max(20)/10.) * (prev >= 0)
    return torch.cat((obs, visible[..., None], delta, delta.norm(dim=-1, keepdim=True),
                      offset, offset.norm(dim=-1, keepdim=True), lag[..., None]), dim=-1)


def blend(z, visible, logits):
    seen = visible.long().cumsum(1)
    alpha = torch.where(seen == 1, 1., logits.sigmoid()) * visible
    state = torch.zeros_like(z[:, 0])
    pred = []
    for x, a in zip(z.unbind(1), alpha.unbind(1)):
        state = torch.lerp(state, x, a[:, None])
        pred.append(state)
    return torch.stack(pred, 1), alpha


class MapMemory(nn.Module):
    """One shared two-layer GRU. Output gate and anchor confidence use no labels at inference."""
    def __init__(self, adaptive=True):
        super().__init__()
        self.adaptive = adaptive
        self.gru = nn.GRU(10 if adaptive else 3, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, 2)
        if adaptive:
            with torch.no_grad():
                self.head.bias[0] = -1.1

    def forward(self, f, lesion=None):
        x = f if self.adaptive else f[..., :3]
        if lesion is None:
            h = self.gru(x)[0]
        else:
            # Clamp the upper state before it is fed into the next recurrent step.
            state, seq = None, []
            for step in x.unbind(1):
                _, state = self.gru(step[:, None], state)
                state = torch.stack((state[0], state[1]*lesion))
                seq.append(state[-1])
            h = torch.stack(seq, 1)
        y = self.head(h)
        if not self.adaptive:
            return y, None, None, h
        pred, alpha = blend(x[..., :2], x[..., 2].bool(), y[..., 0])
        return pred, alpha, y[..., 1], h


def rotate(xy, angle):
    c, s = angle.cos(), angle.sin()
    x, y = xy.unbind(-1)
    return torch.stack((x*c-y*s, x*s+y*c), -1)


def angle_wrap(a):
    return torch.atan2(a.sin(), a.cos())


def sample_vision(n, seed):
    g = torch.Generator().manual_seed(seed)
    radius = .2 + 2.6*torch.rand(n, generator=g)
    phi = (torch.rand(n, generator=g)*2-1)*math.pi
    angle = (torch.rand(n, generator=g)*2-1)*math.pi
    body = torch.stack((radius*phi.cos(), radius*phi.sin()), -1)
    return body, angle, rotate(body, angle)


def tracks(n, seed, rate, varied=False):
    """Simulate n independent landmark histories. Ground truth never enters features().
    In the rate sweep every moved example contributes exactly 16 of 32 frames.
    """
    g = torch.Generator().manual_seed(seed)
    def rand(*size):
        return torch.rand(*size, generator=g)
    def polar(r, a):
        return torch.stack((r*a.cos(), r*a.sin()), -1)
    time = torch.arange(32)[None]
    theta = 2*math.pi*rand(n)
    a = polar(.55+1.35*rand(n), theta)
    # A mixture of inward, outward and tangential displacements.
    jump = polar(.35+.75*rand(n), 2*math.pi*rand(n))
    b = a + jump
    b = b * (2.15/b.norm(dim=-1, keepdim=True).clamp_min(2.15))
    moved = torch.randperm(n, generator=g) < round(2*rate*n)
    onset = torch.randint(8, 21, (n, 1), generator=g) if varied else torch.full((n,1), 16)
    changed = moved[:, None] & (time >= onset)
    truth = torch.where(changed[..., None], b[:, None], a[:, None])
    noise = .018+.062*rand(n, 1, 1)
    drift = .005*torch.randn(n, 32, 2, generator=g).cumsum(1)
    obs = truth + noise*torch.randn(n, 32, 2, generator=g) + drift
    # Isolated distractors with a new direction, including during the last visible frame.
    fake = (rand(n, 32) < .045) & (time > 1)
    fake &= ~nn.functional.pad(fake[:, :-1], (1,0))
    obs += fake[..., None]*polar(.4+.65*rand(n,32), 2*math.pi*rand(n,32))
    pre_gap = torch.randint(0, 7, (n, 1), generator=g)
    count = torch.randint(1, 13, (n, 1), generator=g)
    visible = ((time < onset-pre_gap) | ((time >= onset) & (time < onset+count)))
    visible &= rand(n, 32) > .12
    visible |= (time == 0) | (time == onset)
    return (features(obs, visible), truth, (~changed & ~fake).float(),
            changed, fake & visible)
