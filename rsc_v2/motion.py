"""Denoise causal odometry, then integrate in SE(2). Only the initial pose is supplied."""
import csv
import math

import torch
from torch import nn

from fit import HOME, SEEDS, train_one
from model import rotate


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3, 32, batch_first=True)
        self.out = nn.Linear(32, 3)

    def forward(self, u):
        # Keep the physical integrator exact for zero sensor residual.
        return u + .01*self.out(self.gru(10*u)[0])*(torch.arange(u.shape[1], device=u.device)>0)[None,:,None]


def integrate(odometry, start):
    yaw = start[:, None]+odometry[..., 2].cumsum(1)
    dxy = rotate(odometry[..., :2], yaw-odometry[..., 2])
    return dxy.cumsum(1), yaw


def synthetic(n, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(48)[None, :, None]
    amp = (torch.rand(n,1,3,generator=g)*2-1)*torch.tensor([.05,.04,.10])
    phase = torch.rand(n,1,3,generator=g)*6.28
    freq = .08+torch.rand(n,1,3,generator=g)*.36
    u = amp*torch.sin(freq*t+phase)
    u[..., 2] += (torch.rand(n,1,generator=g)-.5)*.39
    noisy = u+torch.randn(n,48,3,generator=g)*torch.tensor([.009,.009,math.radians(1.4)])
    noisy[:, 0] = u[:, 0] = 0.
    return noisy, u


def loss(net, x, y):
    d = net(x)-y
    return (100*d).square().mean(), d.norm(dim=-1).mean()


def fit(out, device="cpu", seeds=SEEDS, epochs=20):
    tr, val = synthetic(4000,4110), synthetic(512,4210)
    log = []
    for seed in seeds:
        torch.manual_seed(seed+200)
        state = train_one("motion",seed,Motion(),tr,val,400,epochs,loss,device,log)
        torch.save(state, out/("motion_%d.pt"%seed))
    with (out/"motion.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["seed","name","epoch","validation_action_l2"])
        w.writerows(log)


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=type(HOME),default=HOME/"retrained")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if any(args.out.glob("motion_*.pt")):
        p.error("Motion checkpoints already present. Use a new directory.")
    torch.set_num_threads(4)
    fit(args.out,args.device)
