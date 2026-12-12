"""Train two frame encoders and one recurrent memory per initialization; CPU by default."""
import argparse
import csv
from pathlib import Path
import torch
from torch import nn
from environment import scenario, verify_geometry, TRAIN_SEED, VALID_SEED, DEFAULT_FOV, RESULTS, fov_angle

DEFAULT_SEEDS = [7, 19, 43]


class FrameEncoder(nn.Module):
    def __init__(self, heading=True):
        super().__init__()
        self.heading = heading
        self.layers = nn.Sequential(nn.Linear(7, 64), nn.Tanh(), nn.Linear(64, 64),
                                    nn.Tanh(), nn.Linear(64, 2))

    def forward(self, x):
        if not self.heading:
            # Drop heading while keeping exactly the same network dimensions.
            x = torch.cat((x[..., :2], torch.zeros_like(x[..., 2:4]), x[..., 4:]), dim=-1)
        return self.layers(x)


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3, 48, batch_first=True)
        self.readout = nn.Linear(48, 2)

    def forward(self, features):
        h, _ = self.gru(features)
        return self.readout(h), h


def encode_observations(model, x):
    visible = x[..., 4:5]
    return torch.cat((model(x) * visible, visible), dim=-1)


def tensors(data):
    # One persistent memory per identifiable landmark, with shared network weights.
    return tuple(torch.from_numpy(a.swapaxes(1,2).copy()).flatten(0,1)
                 for a in (data.x, data.world, data.usable))


def fit(model, training, validation, epochs, batch_size, lr, tag, history, generator):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    recurrent = isinstance(model, Memory)

    def loss(batch):
        x, y, mask = batch
        out = model(x)[0] if recurrent else model(x)
        return ((out - y).square().sum(-1) * mask).sum() / (2 * mask.sum().clamp_min(1))

    best_error, best = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        indices = torch.randperm(len(training[0]), generator=generator)
        for start in range(0, len(indices), batch_size):
            group = indices[start:start + batch_size]
            batch = [v[group] for v in training]
            optimizer.zero_grad()
            error = loss(batch)
            error.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = loss(validation).item()
        history.append((tag, epoch, score))
        if score < best_error:
            best_error = score
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    print("{} best validation MSE {:.5f}".format(tag, best_error), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--fov", type=fov_angle, default=DEFAULT_FOV)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--n-train", type=int, default=1024)
    parser.add_argument("--n-val", type=int, default=384)
    parser.add_argument("--frame-epochs", type=int, default=18)
    parser.add_argument("--memory-epochs", type=int, default=25)
    args = parser.parse_args()
    if min(args.n_train, args.n_val, args.frame_epochs, args.memory_epochs) < 1:
        parser.error("dataset sizes and epoch counts must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    verify_geometry()
    train = tensors(scenario(args.n_train, TRAIN_SEED, fov=args.fov))
    val = tensors(scenario(args.n_val, VALID_SEED, fov=args.fov))
    # Independent frames for coordinate learning. Blanks are included with their
    # world targets, allowing each frame-only baseline to learn its own prior.
    def flatten(seq):
        x, y, valid = seq
        return x.flatten(0, 1)[valid.flatten()], y.flatten(0, 1)[valid.flatten()], torch.ones(int(valid.sum()))
    frame_train, frame_val = flatten(train), flatten(val)
    for seed in args.seeds:
        path = args.out / ("seed_" + str(seed))
        path.mkdir(exist_ok=True)
        history, models = [], {}
        for name, heading in [("frame", True), ("no_heading", False)]:
            torch.manual_seed(seed)
            encoder = FrameEncoder(heading)
            fit(encoder, frame_train, frame_val, args.frame_epochs, 1024, 0.003,
                name, history, torch.Generator().manual_seed(seed + 1))
            models[name] = encoder
        with torch.no_grad():
            train_seq = (encode_observations(models["frame"], train[0]), *train[1:])
            val_seq = (encode_observations(models["frame"], val[0]), *val[1:])
        torch.manual_seed(seed + 2)
        memory = Memory()
        fit(memory, train_seq, val_seq, args.memory_epochs, 128, 0.003,
            "memory", history, torch.Generator().manual_seed(seed + 3))
        states = {k: m.state_dict() for k, m in dict(models, memory=memory).items()}
        states["config"] = dict(version=2, landmarks=5, fov=args.fov, n_train=args.n_train,
                                n_val=args.n_val, frame_epochs=args.frame_epochs, memory_epochs=args.memory_epochs)
        torch.save(states, path / "models.pt")
        with (path / "training.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "epoch", "val_mse"])
            writer.writerows(history)
        print("Saved", path, flush=True)


if __name__ == "__main__":
    main()

