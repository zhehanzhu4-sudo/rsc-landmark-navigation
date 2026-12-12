"""用独立线性探针检验 GRU 隐状态包含哪些空间变量。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from environment import LANDMARKS, RESULTS, scenario, fov_angle
from experiment_tools import load_models, predict, save_figure, style
from train import DEFAULT_SEEDS, encode_observations


TRAIN_PROBE_SEED = 1403
TEST_PROBE_SEED = 2403
RIDGE = 1e-2
MECHANISM_SEED = 3403
RANDOM_SUBSPACES = 64
RECURRENT_RANDOM_SUBSPACES = 16


def standardize(x, mean=None, scale=None):
    if mean is None:
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-8] = 1.0
    return (x - mean) / scale, mean, scale


def fit_ridge(x, y, penalty=RIDGE):
    """带截距的岭回归；标准化参数只由探针训练集估计。"""
    x, mean, scale = standardize(np.asarray(x, dtype=np.float64))
    design = np.concatenate((x, np.ones((len(x), 1))), axis=1)
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[-1, -1] = 0.0
    weights = np.linalg.solve(design.T @ design + regularizer, design.T @ y)
    return mean, scale, weights


def apply_ridge(probe, x):
    mean, scale, weights = probe
    x, _, _ = standardize(np.asarray(x, dtype=np.float64), mean, scale)
    design = np.concatenate((x, np.ones((len(x), 1))), axis=1)
    return design @ weights


def variance_score(predicted, actual):
    """计算多输出决定系数；目标无方差时返回缺失值。"""
    residual = np.square(predicted - actual).sum()
    reference = np.square(actual - actual.mean(axis=0)).sum()
    if reference < 1e-12:
        return float("nan")
    return float(1.0 - residual / reference)


def make_targets(data):
    n, time, landmarks, _ = data.world.shape
    heading = np.broadcast_to(
        np.stack((np.cos(data.theta), np.sin(data.theta)), axis=-1)[:, :, None, :],
        (n, time, landmarks, 2),
    )
    position = np.broadcast_to(data.position[:, :, None, :], (n, time, landmarks, 2))
    identity = np.broadcast_to(np.eye(LANDMARKS)[None, None, :, :],
                               (n, time, landmarks, LANDMARKS))
    return {"world": data.world, "position": position,
            "heading": heading, "identity": identity}


def visible_training_set(models, n, fov):
    """探针只在独立、当前可见的样本上拟合。"""
    data = scenario(n, TRAIN_PROBE_SEED, mode="mixed", fov=fov)
    _, hidden = predict(models, data)
    mask = data.x[..., 4].astype(bool)
    target = make_targets(data)
    probes = {name: fit_ridge(hidden[mask], value[mask]) for name, value in target.items()}
    return probes


def readout_parameters(models):
    """读取训练好的 GRU 坐标输出层。"""
    readout = models[2].readout
    return readout.weight.detach().numpy(), readout.bias.detach().numpy()


def causal_ablation(models, n, fov, seed):
    """删除坐标输出子空间，并与相同维度的随机子空间比较。"""
    data = scenario(n, MECHANISM_SEED, mode="lasting", fov=fov)
    prediction, hidden = predict(models, data)
    hidden = data.target(hidden)[:, 6:]
    target = data.target(data.world)[:, 6:]
    normal = data.target(prediction["gru"])[:, 6:]
    weight, bias = readout_parameters(models)
    center = hidden.mean(axis=(0, 1), keepdims=True)
    centered = hidden - center

    # 输出权重的行空间正是坐标读出使用的二维隐藏状态子空间。
    position_basis = np.linalg.qr(weight.T)[0][:, :2]
    removed = centered - (centered @ position_basis) @ position_basis.T + center
    position_prediction = removed @ weight.T + bias

    rng = np.random.default_rng(seed + 9107)
    random_error = np.zeros(hidden.shape[:2], dtype=np.float64)
    for _ in range(RANDOM_SUBSPACES):
        basis = np.linalg.qr(rng.normal(size=(hidden.shape[-1], 2)))[0]
        control = centered - (centered @ basis) @ basis.T + center
        control_prediction = control @ weight.T + bias
        random_error += np.linalg.norm(control_prediction - target, axis=-1)
    random_error /= RANDOM_SUBSPACES

    errors = {
        "normal": np.linalg.norm(normal - target, axis=-1).mean(axis=1),
        "position_subspace_removed": np.linalg.norm(position_prediction - target, axis=-1).mean(axis=1),
        "random_subspace_removed": random_error.mean(axis=1),
    }
    return errors


@torch.inference_mode()
def recurrent_intervention(models, n, fov, seed):
    """在首次遮挡开始时干预循环状态，再继续运行余下序列。"""
    data = scenario(n, MECHANISM_SEED + 2, mode="lasting", fov=fov)
    frame, _, memory = models
    x = torch.from_numpy(data.x)
    all_features = encode_observations(frame, x)
    row = torch.arange(n)
    target_id = torch.from_numpy(data.target_id)
    features = all_features[row, :, target_id]
    prefix, state = memory.gru(features[:, :6])
    continuation = features[:, 6:]
    normal_hidden, _ = memory.gru(continuation, state)

    weight = memory.readout.weight.detach().numpy()
    position_basis = np.linalg.qr(weight.T)[0][:, :2]
    raw_state = state[0].numpy()
    center = raw_state.mean(axis=0, keepdims=True)
    centered = raw_state - center
    removed = centered - (centered @ position_basis) @ position_basis.T + center
    removed_hidden, _ = memory.gru(continuation, torch.from_numpy(removed[None].astype("float32")))

    rng = np.random.default_rng(seed + 12011)
    random_error = np.zeros((n, continuation.shape[1]), dtype=np.float64)
    target = data.target(data.world)[:, 6:]
    for _ in range(RECURRENT_RANDOM_SUBSPACES):
        basis = np.linalg.qr(rng.normal(size=(raw_state.shape[-1], 2)))[0]
        control = centered - (centered @ basis) @ basis.T + center
        control_hidden, _ = memory.gru(continuation, torch.from_numpy(control[None].astype("float32")))
        control_prediction = memory.readout(control_hidden).numpy()
        random_error += np.linalg.norm(control_prediction - target, axis=-1)
    random_error /= RECURRENT_RANDOM_SUBSPACES

    errors = {
        "normal": np.linalg.norm(memory.readout(normal_hidden).numpy() - target, axis=-1),
        "position_state_removed": np.linalg.norm(memory.readout(removed_hidden).numpy() - target, axis=-1),
        "random_state_removed": random_error,
    }
    return errors


def update_trajectory(models, n, fov):
    """比较地标移动与静止配对条件下的隐藏状态和坐标输出。"""
    moved = scenario(n, MECHANISM_SEED + 1, mode="update", evidence=5, moved=True, fov=fov)
    static = scenario(n, MECHANISM_SEED + 1, mode="update", evidence=5, moved=False, fov=fov)
    moved_prediction, moved_hidden = predict(models, moved)
    static_prediction, static_hidden = predict(models, static)
    moved_hidden = moved.target(moved_hidden)
    static_hidden = static.target(static_hidden)
    moved_output = moved.target(moved_prediction["gru"])
    static_output = static.target(static_prediction["gru"])
    a = moved.target(moved.world)[:, 0]
    b = moved.target(moved.world)[:, -1]
    direction = b - a
    denominator = np.square(direction).sum(axis=1).clip(min=1e-12)

    rows = []
    for frame in range(moved_hidden.shape[1]):
        hidden_divergence = np.linalg.norm(moved_hidden[:, frame] - static_hidden[:, frame], axis=1)
        moved_progress = ((moved_output[:, frame] - a) * direction).sum(axis=1) / denominator
        static_progress = ((static_output[:, frame] - a) * direction).sum(axis=1) / denominator
        moved_error = np.linalg.norm(moved_output[:, frame] - b, axis=1)
        rows.extend([
            ("hidden_divergence", frame + 1, hidden_divergence),
            ("moved_progress", frame + 1, moved_progress),
            ("static_progress", frame + 1, static_progress),
            ("moved_error_to_B", frame + 1, moved_error),
        ])
    return rows


def evaluate_seed(models, n_train, n_test, fov):
    probes = visible_training_set(models, n_train, fov)
    data = scenario(n_test, TEST_PROBE_SEED, mode="lasting", fov=fov)
    _, hidden = predict(models, data)
    target = make_targets(data)
    rows = []

    # 前六帧可见，之后持续遮挡；逐帧结果显示表征随时间的变化。
    for frame in range(hidden.shape[1]):
        for name in ("world", "position", "heading"):
            predicted = apply_ridge(probes[name], hidden[:, frame].reshape(-1, hidden.shape[-1]))
            actual = target[name][:, frame].reshape(-1, target[name].shape[-1])
            score = variance_score(predicted, actual)
            rows.append((name, frame + 1, score))

        predicted = apply_ridge(probes["identity"], hidden[:, frame].reshape(-1, hidden.shape[-1]))
        actual = np.broadcast_to(np.arange(LANDMARKS)[None, :], (n_test, LANDMARKS)).reshape(-1)
        rows.append(("identity", frame + 1, float((predicted.argmax(axis=1) == actual).mean())))
    return rows


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def summarize_rows(rows, key_indices):
    grouped = {}
    for row in rows:
        key = tuple(row[index] for index in key_indices)
        grouped.setdefault(key, []).append(row[-1])
    summary = []
    for key, values in grouped.items():
        values = np.asarray(values, dtype=np.float64)
        spread = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
        summary.append((*key, float(values.mean()), spread))
    return summary


def plot(rows, output):
    labels = {"world": "Landmark world position", "position": "Observer position (control)",
              "heading": "Observer heading (control)"}
    colors = {"world": "#007e71", "position": "#987638", "heading": "#88517d"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for name, label in labels.items():
        selected = [row for row in rows if row[0] == name]
        left.plot([row[1] for row in selected], [row[2] for row in selected],
                  label=label, color=colors[name], lw=1.9)
    left.axvspan(6.5, 32.5, color="#eeeeee", zorder=-1)
    left.axhline(0, color="0.55", lw=.8)
    style(left, "Trial frame", "Cross-validated score", "Linear decoding from GRU state")
    left.legend(frameon=False, fontsize=7.7)

    selected = [row for row in rows if row[0] == "identity"]
    right.plot([row[1] for row in selected], [100 * row[2] for row in selected],
               color="#315e91", lw=1.9)
    right.axhline(100 / LANDMARKS, color="0.5", ls="--", lw=1, label="Chance")
    right.axvspan(6.5, 32.5, color="#eeeeee", zorder=-1)
    right.set_ylim(0, 100)
    style(right, "Trial frame", "Identity accuracy (%)", "Landmark identity negative control")
    right.legend(frameon=False, fontsize=8)
    save_figure(fig, output / "representation.png")


def plot_mechanisms(ablation, trajectory, output):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.45), constrained_layout=True)
    labels = {"normal": "Normal", "position_subspace_removed": "Position subspace removed",
              "random_subspace_removed": "Random 2D subspace removed"}
    keys = list(labels)
    axes[0].bar(range(3), [ablation[key] for key in keys],
                color=["#315e91", "#b94f45", "#8b8b8b"])
    axes[0].set_xticks(range(3), [labels[key] for key in keys], rotation=18, ha="right")
    style(axes[0], "", "Mean error", "Causal readout ablation")

    hidden = [row for row in trajectory if row[0] == "hidden_divergence"]
    axes[1].plot([row[1] for row in hidden], [row[2] for row in hidden], color="#88517d", lw=2)
    axes[1].axvspan(10.5, 15.5, color="#dceee8", zorder=-1)
    style(axes[1], "Trial frame", "Moved-static distance", "Hidden-state separation")

    for name, label, color in (("moved_progress", "Moved A→B", "#007e71"),
                               ("static_progress", "Static control", "#987638")):
        selected = [row for row in trajectory if row[0] == name]
        axes[2].plot([row[1] for row in selected], [row[2] for row in selected],
                     label=label, color=color, lw=2)
    axes[2].axhline(0, color="0.55", lw=.8)
    axes[2].axhline(1, color="0.55", lw=.8, ls="--")
    axes[2].axvspan(10.5, 15.5, color="#dceee8", zorder=-1)
    style(axes[2], "Trial frame", "Projection from A toward B", "Memory update trajectory")
    axes[2].legend(frameon=False, fontsize=8)
    save_figure(fig, output / "mechanisms.png")


def plot_recurrent(rows, output):
    labels = {"normal": "Normal state", "position_state_removed": "Position state removed",
              "random_state_removed": "Random 2D state removed"}
    colors = {"normal": "#315e91", "position_state_removed": "#b94f45",
              "random_state_removed": "#8b8b8b"}
    fig, ax = plt.subplots(figsize=(6.2, 3.6), constrained_layout=True)
    for condition, label in labels.items():
        selected = [row for row in rows if row[0] == condition]
        ax.plot([row[1] for row in selected], [row[2] for row in selected],
                label=label, color=colors[condition], lw=2)
    style(ax, "Hidden frame after intervention", "Mean position error",
          "Persistent effect of recurrent-state intervention")
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, output / "recurrent_intervention.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--n-probe", type=int, default=768)
    parser.add_argument("--n-test", type=int, default=512)
    parser.add_argument("--fov", type=fov_angle)
    args = parser.parse_args()
    if min(args.n_probe, args.n_test) < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("样本数必须为正数，模型种子不能重复")

    torch.set_num_threads(2)
    output = args.out / "representation_analysis"
    output.mkdir(parents=True, exist_ok=True)
    by_seed, ablation_by_seed, trajectory_by_seed, recurrent_by_seed, configs = [], [], [], [], []
    for seed in args.seeds:
        models, config = load_models(args.out, seed)
        configs.append(config)
        fov = args.fov if args.fov is not None else config["fov"]
        for variable, frame, value in evaluate_seed(models, args.n_probe, args.n_test, fov):
            by_seed.append((seed, variable, frame, value))
        for condition, values in causal_ablation(models, args.n_test, fov, seed).items():
            ablation_by_seed.append((seed, condition, float(values.mean())))
        for metric, frame, values in update_trajectory(models, args.n_test, fov):
            trajectory_by_seed.append((seed, metric, frame, float(values.mean())))
        for condition, values in recurrent_intervention(models, args.n_test, fov, seed).items():
            for frame in range(values.shape[1]):
                recurrent_by_seed.append((seed, condition, frame + 1, float(values[:, frame].mean())))
    if any(config != configs[0] for config in configs[1:]):
        raise ValueError("所有权重必须使用相同训练配置")

    grouped = {}
    for seed, variable, frame, value in by_seed:
        grouped.setdefault((variable, frame), []).append(value)
    summary = []
    for (variable, frame), values in grouped.items():
        finite = np.asarray(values)[np.isfinite(values)]
        mean = float(finite.mean()) if len(finite) else float("nan")
        spread = float(finite.std(ddof=1)) if len(finite) > 1 else float("nan")
        summary.append((variable, frame, mean, spread))
    write_csv(output / "by_seed.csv", ["seed", "variable", "frame", "value"], by_seed)
    write_csv(output / "summary.csv", ["variable", "frame", "mean", "sd_across_seeds"], summary)
    plot([(variable, frame, mean) for variable, frame, mean, _ in summary], output)
    ablation_summary = summarize_rows(ablation_by_seed, (1,))
    trajectory_summary = summarize_rows(trajectory_by_seed, (1, 2))
    write_csv(output / "ablation_by_seed.csv", ["seed", "condition", "mean_error"], ablation_by_seed)
    write_csv(output / "ablation_summary.csv", ["condition", "mean_error", "sd_across_seeds"],
              ablation_summary)
    write_csv(output / "update_trajectory_by_seed.csv", ["seed", "metric", "frame", "value"],
              trajectory_by_seed)
    write_csv(output / "update_trajectory_summary.csv",
              ["metric", "frame", "mean", "sd_across_seeds"], trajectory_summary)
    plot_mechanisms({row[0]: row[1] for row in ablation_summary},
                    [(row[0], row[1], row[2]) for row in trajectory_summary], output)
    recurrent_summary = summarize_rows(recurrent_by_seed, (1, 2))
    write_csv(output / "recurrent_intervention_by_seed.csv",
              ["seed", "condition", "hidden_frame", "mean_error"], recurrent_by_seed)
    write_csv(output / "recurrent_intervention_summary.csv",
              ["condition", "hidden_frame", "mean_error", "sd_across_seeds"], recurrent_summary)
    plot_recurrent([(row[0], row[1], row[2]) for row in recurrent_summary], output)
    metadata = {"probe_scene_seed": TRAIN_PROBE_SEED, "test_scene_seed": TEST_PROBE_SEED,
                "n_probe_trials": args.n_probe, "n_test_trials": args.n_test,
                "model_seeds": args.seeds, "test_fov": fov, "ridge_penalty": RIDGE,
                "probe_fit_frames": "currently visible frames from independent mixed trajectories",
                "test_condition": "six visible frames followed by 26 hidden frames",
                "mechanism_scene_seed": MECHANISM_SEED,
                "random_ablation_subspaces": RANDOM_SUBSPACES,
                "recurrent_random_subspaces": RECURRENT_RANDOM_SUBSPACES,
                "causal_scope": ["hidden-state intervention immediately before the trained readout",
                                 "state intervention at the first hidden frame followed by recurrent replay"]}
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("表征分析完成：{} 个模型初始化，结果位于 {}".format(len(args.seeds), output))


if __name__ == "__main__":
    main()
