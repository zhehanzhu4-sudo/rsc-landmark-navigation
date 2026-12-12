"""从逐试次数据复算位姿消融结果。"""
import argparse
import csv
from pathlib import Path

import numpy as np

from environment import RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    folder = args.out / "pose_ablation"
    with (folder / "by_seed.csv").open(encoding="utf-8") as handle:
        details = list(csv.DictReader(handle))
    grouped = {}
    for row in details:
        with np.load(folder / ("trials_{}.npz".format(row["seed"])), allow_pickle=False) as arrays:
            values = arrays["{}__{}".format(row["condition"], row["model"])]
        assert values.shape == (512,) and np.isfinite(values).all()
        mean = float(values.mean(dtype=np.float64))
        np.testing.assert_allclose(mean, float(row["mean_error"]), rtol=1e-10)
        grouped.setdefault((row["condition"], row["model"]), []).append(mean)
    with (folder / "summary.csv").open(encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    for row in summary:
        values = grouped[(row["condition"], row["model"])]
        np.testing.assert_allclose(np.mean(values), float(row["mean_error"]), rtol=1e-10)
        np.testing.assert_allclose(np.std(values, ddof=1), float(row["sd_across_seeds"]), rtol=1e-10)
    assert len(summary) == 12
    print("位姿消融校验通过：{} 个条件与模型组合。".format(len(summary)))


if __name__ == "__main__":
    main()
