"""Recompute every reported average and seed-level standard deviation from per-trial arrays."""
import csv
from pathlib import Path
import argparse
import numpy as np

from environment import verify_geometry, RESULTS


def key(row):
    return tuple(row[field] for field in ("experiment","condition","model","metric","index"))


def check(folder):
    with (folder/"by_seed.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    reference = {}
    count = None
    for seed in sorted({r["seed"] for r in rows}):
        selected = [r for r in rows if r["seed"] == seed]
        with np.load(folder/("trials_"+seed+".npz"),allow_pickle=False) as arrays:
            assert len(arrays.files) == len(selected)
            for row in selected:
                k = key(row)
                arr = arrays["__".join(k)]
                if count is None:
                    count = len(arr)
                assert arr.shape == (count,)
                value = np.mean(arr,dtype=np.float64)
                np.testing.assert_allclose(value,float(row["value"]),rtol=1e-10,atol=1e-12)
                reference.setdefault(k, []).append(value)
    with (folder/"summary.csv").open(encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == len(reference)
    for row in summary:
        vals = reference[key(row)]
        np.testing.assert_allclose(np.mean(vals),float(row["mean"]),rtol=1e-10,atol=1e-12)
        sd = np.std(vals,ddof=1) if len(vals)>1 else float("nan")
        np.testing.assert_allclose(sd,float(row["sd_across_seeds"]),equal_nan=True)
    print("{}: verified {} aggregate rows and {} trials per seed.".format(folder.name,len(summary),count))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=RESULTS)
    args = p.parse_args()
    verify_geometry()
    for name in ("experiment1_rotation","experiment2_occlusion","experiment3_update"):
        check(args.out/name)

