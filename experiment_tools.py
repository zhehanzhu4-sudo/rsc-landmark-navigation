"""Shared inference, per-trial measurements and command-line output for three experiments."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from environment import RESULTS, DEFAULT_FOV, fov_angle
from train import FrameEncoder, Memory, encode_observations, DEFAULT_SEEDS

COLORS = {"frame": "#315e91", "no_heading": "#987638", "gru": "#007e71",
          "hold": "#cc661d", "frozen": "#88517d", "probe": "#4d75ac", "geometry": "#58717d"}
FIELDS = ["experiment", "condition", "model", "metric", "index"]


def distances(predicted, actual):
    return np.linalg.norm(predicted - actual, axis=-1)


def load_models(root, seed):
    f = root / ("seed_" + str(seed)) / "models.pt"
    if not f.is_file():
        raise FileNotFoundError("Missing {}. Run train.py --out {} --seeds {} first.".format(f, root, seed))
    states = torch.load(f, map_location="cpu", weights_only=True)
    if states.get("config", {}).get("version") != 2:
        raise ValueError("A five-landmark checkpoint is required. Train in results_fov5 or a fresh directory.")
    models = FrameEncoder(), FrameEncoder(heading=False), Memory()
    for model, name in zip(models, ["frame", "no_heading", "memory"]):
        model.load_state_dict(states[name])
        model.eval()
    return models, states["config"]


@torch.inference_mode()
def predict(models, episodes):
    frame, no_heading, memory = models
    x = torch.from_numpy(episodes.x)
    n, time, landmarks, _ = x.shape
    features = encode_observations(frame, x).transpose(1,2).reshape(n*landmarks,time,3)
    recurrent, hidden = memory(features)
    recurrent = recurrent.reshape(n,landmarks,time,2).transpose(1,2)
    hidden = hidden.reshape(n,landmarks,time,-1).transpose(1,2)
    current = frame(x).numpy()
    visible = episodes.x[..., 4].astype(bool)
    latest = np.maximum.accumulate(np.where(visible, np.arange(time)[None,:,None], -1), axis=1)
    hold = current[np.arange(n)[:,None,None],latest.clip(min=0),np.arange(landmarks)[None,None,:]]
    hold[latest < 0] = 0
    return {"frame": current, "no_heading": no_heading(x).numpy(), "gru": recurrent.numpy(),
            "hold": hold}, hidden.numpy()


class TrialMetrics:
    """One array of per-episode values per condition, model, metric and time point."""
    def __init__(self, n):
        self.n = n
        self.data = {}

    def add(self, experiment, condition, model, metric, index, values):
        values = np.asarray(values)
        if values.ndim == 2:
            values = values.mean(axis=1, dtype=np.float64)
        if values.shape != (self.n,) or not np.isfinite(values).all():
            raise ValueError("Expected one finite value per held-out trial")
        key = (experiment, condition, model, metric, index)
        if key in self.data:
            raise ValueError("Duplicate measurement: " + str(key))
        self.data[key] = values


def options(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out", type=Path, default=RESULTS,
                   help="Directory holding seed_*/models.pt and the result folders")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    p.add_argument("--n-test", type=int, default=512)
    p.add_argument("--fov", type=fov_angle, help="Test horizontal FOV in degrees; default follows checkpoint.")
    a = p.parse_args()
    if a.n_test < 1 or len(a.seeds) != len(set(a.seeds)):
        p.error("Provide a positive test size and distinct seeds")
    return a


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def run(name, measure, plot, args):
    torch.set_num_threads(2)
    folder = args.out / name
    folder.mkdir(parents=True, exist_ok=True)
    seed_rows, per_key = [], {}
    for i, seed in enumerate(args.seeds):
        models, config = load_models(args.out, seed)
        fov = args.fov if args.fov is not None else config["fov"]
        if i == 0:
            first_config = config
        elif config != first_config:
            raise ValueError("Use checkpoints trained with the same configuration across seeds.")
        metrics = measure(models, args.n_test, fov)
        arrays = {}
        for key, arr in metrics.data.items():
            mean = float(np.mean(arr, dtype=np.float64))
            per_key.setdefault(key, []).append(mean)
            seed_rows.append((seed, *key, mean))
            arrays["__".join(map(str, key))] = arr
        np.savez_compressed(folder / ("trials_{}.npz".format(seed)), **arrays)
        if i == 0:
            first_models = models
    summary = {k:(float(np.mean(v)), float(np.std(v, ddof=1)) if len(v)>1 else float("nan"))
               for k,v in per_key.items()}
    write_csv(folder / "by_seed.csv", ["seed", *FIELDS, "value"], seed_rows)
    write_csv(folder / "summary.csv", [*FIELDS,"mean","sd_across_seeds"],
              ((*k,*v) for k,v in summary.items()))
    plot(summary, folder, first_models, args.n_test, fov)
    metadata = dict(training=first_config, test_fov=fov, n_test=args.n_test, seeds=args.seeds)
    (folder/"run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("{}: {} trials per condition, {} initialization(s) -> {}".format(
          name, args.n_test, len(args.seeds), folder), flush=True)
    return seed_rows, summary


def style(ax, xlabel, ylabel, title):
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.17)


def save_figure(fig, file):
    fig.savefig(file, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)

