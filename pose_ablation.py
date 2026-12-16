"""比较完整绝对位姿、自身运动加初始方向锚点和完全无绝对位姿。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from environment import RESULTS, scenario, fov_angle
from experiment_tools import load_models, predict, save_figure, style
from train import DEFAULT_SEEDS


TRAIN_SEED = 4101
VALID_SEED = 4202
TEST_SEED = 4303


class OdometryMemory(nn.Module):
    """根据视觉身体坐标、可见性和自身运动更新世界坐标记忆。"""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(8, 64, batch_first=True)
        self.readout = nn.Linear(64, 2)

    def forward(self, features):
        hidden, _ = self.gru(features)
        return self.readout(hidden)


def make_features(data, anchored):
    n, time, landmarks, _ = data.x.shape
    visible = data.x[..., 4:5]
    body = data.x[..., :2] * visible
    actions = np.broadcast_to(data.actions[:, :, None, :], (n, time, landmarks, 3))
    anchor = np.zeros((n, time, landmarks, 2), dtype=np.float32)
    if anchored:
        anchor[:, 0, :, 0] = np.cos(data.theta[:, 0, None])
        anchor[:, 0, :, 1] = np.sin(data.theta[:, 0, None])
    return np.concatenate((body, visible, actions, anchor), axis=-1).astype("float32")


def tensors(data, anchored):
    arrays = (make_features(data, anchored), data.world, data.usable)
    return tuple(torch.from_numpy(value.swapaxes(1, 2).copy()).flatten(0, 1) for value in arrays)


def loss_value(model, batch):
    x, target, mask = batch
    prediction = model(x)
    error = (prediction - target).square().sum(axis=-1)
    return (error * mask).sum() / (2 * mask.sum().clamp_min(1))


def fit(model, training, validation, epochs, seed):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(seed + 1)
    best_loss, best = float("inf"), None
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(training[0]), generator=generator)
        for start in range(0, len(order), 128):
            batch = [value[order[start:start + 128]] for value in training]
            optimizer.zero_grad()
            loss = loss_value(model, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation_loss = float(loss_value(model, validation))
        if validation_loss < best_loss:
            best_loss = validation_loss
            best = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best)
    return best_loss


def train_models(root, seeds, n_train, n_val, epochs, fov):
    training_data = scenario(n_train, TRAIN_SEED, mode="mixed", fov=fov)
    validation_data = scenario(n_val, VALID_SEED, mode="mixed", fov=fov)
    folder = root / "pose_ablation"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        states = {}
        for offset, anchored in enumerate((True, False)):
            torch.manual_seed(seed + offset)
            model = OdometryMemory()
            score = fit(model, tensors(training_data, anchored), tensors(validation_data, anchored),
                        epochs, seed + offset * 100)
            name = "initial_heading_anchor" if anchored else "no_absolute_pose"
            states[name] = model.state_dict()
            print("{} seed {} validation MSE {:.5f}".format(name, seed, score), flush=True)
        states["config"] = {"version": 1, "n_train": n_train, "n_val": n_val,
                            "epochs": epochs, "fov": fov}
        torch.save(states, folder / ("models_{}.pt".format(seed)))


def load_pose_models(root, seed):
    path = root / "pose_ablation" / ("models_{}.pt".format(seed))
    if not path.is_file():
        raise FileNotFoundError("缺少 {}，请先运行 pose_ablation.py --train".format(path))
    states = torch.load(path, map_location="cpu", weights_only=True)
    models = {}
    for name in ("initial_heading_anchor", "no_absolute_pose"):
        model = OdometryMemory()
        model.load_state_dict(states[name])
        model.eval()
        models[name] = model
    return models, states["config"]


@torch.inference_mode()
def direct_prediction(model, data, anchored):
    features = torch.from_numpy(make_features(data, anchored)).transpose(1, 2)
    n, landmarks, time, width = features.shape
    output = model(features.reshape(n * landmarks, time, width))
    return output.reshape(n, landmarks, time, 2).transpose(1, 2).numpy()


def trial_error(prediction, data):
    prediction = data.target(prediction)
    target = data.target(data.world)
    mask = data.target(data.usable)
    error = np.linalg.norm(prediction - target, axis=-1)
    return (error * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)


def evaluate(root, seeds, n_test, requested_fov):
    settings = (("rotation", {}), ("walk", {}), ("lasting", {}),
                ("update", {"evidence": 5, "moved": True}))
    rows, trials = [], {}
    configs = []
    for seed in seeds:
        pose_models, config = load_pose_models(root, seed)
        full_models, full_config = load_models(root, seed)
        configs.append(config)
        fov = requested_fov if requested_fov is not None else config["fov"]
        if abs(fov - full_config["fov"]) > 1e-9:
            raise ValueError("位姿消融模型与完整模型的视野必须一致")
        seed_trials = {}
        for index, (condition, extra) in enumerate(settings):
            data = scenario(n_test, TEST_SEED + index, mode=condition, fov=fov, **extra)
            full_prediction, _ = predict(full_models, data)
            predictions = {
                "full_pose": full_prediction["gru"],
                "initial_heading_anchor": direct_prediction(
                    pose_models["initial_heading_anchor"], data, True),
                "no_absolute_pose": direct_prediction(pose_models["no_absolute_pose"], data, False),
            }
            for model, prediction in predictions.items():
                values = trial_error(prediction, data)
                rows.append((seed, condition, model, float(values.mean())))
                seed_trials["{}__{}".format(condition, model)] = values
        trials[seed] = seed_trials
    if any(config != configs[0] for config in configs[1:]):
        raise ValueError("位姿消融权重的训练配置不一致")
    return rows, trials, configs[0]


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def summarize(rows):
    grouped = {}
    for seed, condition, model, value in rows:
        grouped.setdefault((condition, model), []).append(value)
    return [(*key, float(np.mean(values)), float(np.std(values, ddof=1)))
            for key, values in grouped.items()]


def plot(summary, folder):
    conditions = ["rotation", "walk", "lasting", "update"]
    models = ["full_pose", "initial_heading_anchor", "no_absolute_pose"]
    labels = ["Full pose", "Initial heading + odometry", "No absolute pose"]
    colors = ["#315e91", "#007e71", "#b94f45"]
    lookup = {(condition, model): mean for condition, model, mean, _ in summary}
    fig, ax = plt.subplots(figsize=(7.6, 3.8), constrained_layout=True)
    x = np.arange(len(conditions))
    for index, (model, label, color) in enumerate(zip(models, labels, colors)):
        ax.bar(x + (index - 1) * .25, [lookup[condition, model] for condition in conditions],
               width=.23, label=label, color=color)
    ax.set_xticks(x, ["Turn", "Walk + turn", "Long occlusion", "A→B update"])
    style(ax, "", "Mean world-position error", "Removing continuous absolute pose")
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, folder / "pose_ablation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--n-train", type=int, default=1024)
    parser.add_argument("--n-val", type=int, default=384)
    parser.add_argument("--n-test", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--fov", type=fov_angle)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if min(args.n_train, args.n_val, args.n_test, args.epochs) < 1:
        parser.error("样本数和训练轮数必须为正数")
    torch.set_num_threads(2)
    fov = args.fov if args.fov is not None else 120.0
    if args.train:
        train_models(args.out, args.seeds, args.n_train, args.n_val, args.epochs, fov)
    rows, trials, config = evaluate(args.out, args.seeds, args.n_test, args.fov)
    folder = args.out / "pose_ablation"
    summary = summarize(rows)
    write_csv(folder / "by_seed.csv", ["seed", "condition", "model", "mean_error"], rows)
    write_csv(folder / "summary.csv", ["condition", "model", "mean_error", "sd_across_seeds"], summary)
    for seed, arrays in trials.items():
        np.savez_compressed(folder / ("trials_{}.npz".format(seed)), **arrays)
    plot(summary, folder)
    metadata = {"training": config, "test_trials": args.n_test, "test_seed_start": TEST_SEED,
                "seeds": args.seeds,
                "inputs": ["body landmark coordinates", "visibility", "self-motion actions"],
                "anchor": "initial heading only at frame 1; initial position fixed at origin"}
    (folder / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("位姿消融完成，结果位于 {}".format(folder))


if __name__ == "__main__":
    main()
