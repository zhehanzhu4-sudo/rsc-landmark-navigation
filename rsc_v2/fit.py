"""Reproducible training, including a fixed-budget sweep over post-move supervision."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from model import MapMemory, Vision, sample_vision, tracks

SEEDS = (7, 19, 43)
RATES = (.02, .10, .25, .50)
HOME = Path(__file__).resolve().parent


def train_one(tag, seed, model, train, val, batch, epochs, loss, device, history):
    model = model.to(device)
    data = [a.to(device) for a in train]
    check = [a.to(device) for a in val]
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.0001)
    gen = torch.Generator().manual_seed(6100+seed)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0005)
    best = float("inf")
    for ep in range(epochs):
        model.train()
        for indices in torch.randperm(len(data[0]), generator=gen).split(batch):
            idx = indices.to(device)
            opt.zero_grad(set_to_none=True)
            err, _ = loss(model, *[v.index_select(0, idx) for v in data])
            err.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            score = loss(model, *check)[1].item()
        history.append((seed, tag, ep+1, score))
        if score < best:
            best = score
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print("seed %d   %-12s  validation %.5f" % (seed, tag, best), flush=True)
    return state


def vision_loss(model, x, angle, y):
    prediction = model(x, angle)
    return F.mse_loss(prediction, y), (prediction-y).norm(dim=-1).mean()


def memory_loss(model, f, y, anchor):
    pred, _, logits, _ = model(f)
    loss = F.smooth_l1_loss(pred, y, beta=.12)
    if logits is not None:
        # Auxiliary anchor reliability is supervised only during fitting.
        loss = loss + .035*F.binary_cross_entropy_with_logits(logits, anchor)
    return loss, (pred-y).norm(dim=-1).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HOME/"retrained")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    if args.epochs < 1 or args.n < 50 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use positive epochs, n >= 50 and unique weight seeds.")
    if any((args.out/("v2_%d.pt" % s)).exists() for s in args.seeds):
        p.error("Use a fresh output directory to preserve prior runs.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    started = time.monotonic()
    vision_training, vision_val = sample_vision(args.n*6, 4101), sample_vision(4096, 4201)
    datasets = {"plain_%02d"%round(r*100):tracks(args.n, 4102, r) for r in RATES}
    datasets["matched"] = tracks(args.n, 4103, .25, varied=True)
    datasets["adaptive"] = datasets["matched"]
    val = tracks(1024, 4202, .25, varied=True)[:3]
    settings = dict(seeds=list(args.seeds), n=args.n, epochs=args.epochs, device=args.device,
                    torch=str(torch.__version__), training_seeds=[4101,4102,4103],
                    validation_seeds=[4201,4202], counts={})
    for tag, data in datasets.items():
        settings["counts"][tag] = dict(supervised=data[3].numel(), moved=int(data[3].sum()),
                                        visible_glitches=int(data[4].sum()))
    (args.out/"training.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    history = []
    for seed in args.seeds:
        weights = {}
        torch.manual_seed(seed)
        weights["vision"] = train_one("vision", seed, Vision(), vision_training, vision_val,
                                       1024, args.epochs, vision_loss, args.device, history)
        for tag, data in datasets.items():
            torch.manual_seed(seed+100)
            weights[tag] = train_one(tag, seed, MapMemory(tag=="adaptive"), data[:3], val,
                                     500, args.epochs, memory_loss, args.device, history)
        torch.save(weights, args.out/("v2_%d.pt"%seed))
        with (args.out/"training.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed","model","epoch","validation_mean_distance"])
            w.writerows(history)
        print("Saved", seed, "elapsed %.1fs" % (time.monotonic()-started), flush=True)


if __name__ == "__main__":
    main()
