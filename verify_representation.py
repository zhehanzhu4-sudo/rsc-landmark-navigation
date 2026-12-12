"""从分模型结果复算表征分析汇总表。"""
import argparse
import csv
from pathlib import Path

import numpy as np

from environment import RESULTS


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify_grouped(folder, detail_file, summary_file, keys, value, mean, spread):
    details = read_rows(folder / detail_file)
    summary = read_rows(folder / summary_file)
    grouped = {}
    for row in details:
        grouped.setdefault(tuple(row[key] for key in keys), []).append(float(row[value]))
    assert len(summary) == len(grouped)
    for row in summary:
        values = np.asarray(grouped[tuple(row[key] for key in keys)])
        expected_spread = values.std(ddof=1) if len(values) > 1 else float("nan")
        np.testing.assert_allclose(float(row[mean]), values.mean(), rtol=1e-12)
        np.testing.assert_allclose(float(row[spread]), expected_spread, equal_nan=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    folder = args.out / "representation_analysis"
    rows = read_rows(folder / "by_seed.csv")
    summary = read_rows(folder / "summary.csv")

    grouped = {}
    for row in rows:
        grouped.setdefault((row["variable"], row["frame"]), []).append(float(row["value"]))
    assert len(summary) == len(grouped)
    for row in summary:
        values = grouped[(row["variable"], row["frame"])]
        finite = np.asarray(values)[np.isfinite(values)]
        expected_mean = np.mean(finite) if len(finite) else float("nan")
        np.testing.assert_allclose(float(row["mean"]), expected_mean, rtol=1e-12,
                                   equal_nan=True)
        expected = np.std(finite, ddof=1) if len(finite) > 1 else float("nan")
        np.testing.assert_allclose(float(row["sd_across_seeds"]), expected, equal_nan=True)
    assert {int(row["frame"]) for row in summary} == set(range(1, 33))
    assert {row["variable"] for row in summary} == {"world", "position", "heading", "identity"}

    ablation = verify_grouped(folder, "ablation_by_seed.csv", "ablation_summary.csv",
                              ("condition",), "mean_error", "mean_error", "sd_across_seeds")
    errors = {row["condition"]: float(row["mean_error"]) for row in ablation}
    assert errors["position_subspace_removed"] > errors["normal"]
    assert errors["position_subspace_removed"] > errors["random_subspace_removed"]

    trajectory = verify_grouped(folder, "update_trajectory_by_seed.csv",
                                "update_trajectory_summary.csv", ("metric", "frame"),
                                "value", "mean", "sd_across_seeds")
    values = {(row["metric"], int(row["frame"])): float(row["mean"]) for row in trajectory}
    assert max(abs(values["hidden_divergence", frame]) for frame in range(1, 11)) < 1e-7
    assert values["hidden_divergence", 15] > values["hidden_divergence", 10]
    assert values["moved_progress", 15] > values["static_progress", 15]

    recurrent = verify_grouped(folder, "recurrent_intervention_by_seed.csv",
                               "recurrent_intervention_summary.csv",
                               ("condition", "hidden_frame"), "mean_error",
                               "mean_error", "sd_across_seeds")
    recurrent_values = {(row["condition"], int(row["hidden_frame"])): float(row["mean_error"])
                        for row in recurrent}
    assert recurrent_values["position_state_removed", 1] > recurrent_values["normal", 1]
    assert recurrent_values["position_state_removed", 10] > recurrent_values["random_state_removed", 10]
    print("表征、读出消融、循环状态干预和记忆更新轨迹校验通过。")


if __name__ == "__main__":
    main()
