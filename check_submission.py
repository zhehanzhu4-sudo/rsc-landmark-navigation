"""Read-only checks for the published 5-landmark, 512-trial course configuration.

Run from any directory with Python 3.11 + NumPy. Does not train, load pickles,
write results or contact GitHub. Use run_protocol.py for actual model replay.
"""
import csv
import json
import sys
import zipfile
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results_fov5"
STRICT = RESULTS / "strict_protocol"
SEEDS = [7, 19, 43]
EXPERIMENTS = [
    ("experiment1_rotation", 26, "rotation.png"),
    ("experiment2_occlusion", 824, "occlusion.png"),
    ("experiment3_update", 620, "update.png"),
]
FIELDS = ("experiment", "condition", "model", "metric", "index")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def require_file(path):
    check(path.is_file() and path.stat().st_size > 0, f"Missing or empty: {path}")
    with path.open("rb") as handle:
        head = handle.read(100)
    check(not head.startswith(b"version https://git-lfs"), f"Git LFS pointer: {path}")
    if path.suffix == ".png":
        check(head.startswith(b"\x89PNG\r\n\x1a\n"), f"Not PNG: {path}")
    if path.suffix == ".pdf":
        check(head.startswith(b"%PDF-"), f"Not PDF: {path}")


def read_csv(path, count):
    require_file(path)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) == count, f"{path}: expected {count} rows, found {len(rows)}")
    return rows


def keyed(rows, fields):
    table = {tuple(row[k] for k in fields): row for row in rows}
    check(len(table) == len(rows), f"Duplicate key in {fields}")
    return table


def main():
    for name in ("README.md", "RSC_protocol_report.pdf", "requirements.txt",
                 "train.py", "environment.py", "experiment_tools.py", "evaluate.py",
                 "overview.py", "demo.py", "strict_protocol.py", "run_protocol.py",
                 "verify_results.py", "verify_strict.py", "protocol_report.py", "build_report.py"):
        require_file(BASE / name)
    for name in ("demo.png", "experiments.png", "probe.png"):
        require_file(RESULTS / name)
    read_csv(RESULTS / "example_sequence.csv", 160)
    for seed in SEEDS:
        folder = RESULTS / f"seed_{seed}"
        weights = folder / "models.pt"
        require_file(weights)
        with zipfile.ZipFile(weights) as archive:
            check(archive.testzip() is None, f"Checkpoint CRC failure: {seed}")
            check(any(n.endswith("/data.pkl") for n in archive.namelist()), f"Bad checkpoint: {seed}")
        history = read_csv(folder / "training.csv", 61)
        epochs = [(tag, str(i)) for tag, n in (("frame", 18), ("no_heading", 18),
                  ("memory", 25)) for i in range(1, n + 1)]
        check([(r["model"], r["epoch"]) for r in history] == epochs,
              f"Unexpected training log order or missing epoch: seed {seed}")
        check(all(0 <= float(r["val_mse"]) < float("inf") for r in history),
              f"Invalid validation loss: seed {seed}")
    combined, by_seed = [], []
    for name, count, figure in EXPERIMENTS:
        require_file(BASE / (name + ".py"))
        folder = RESULTS / name
        require_file(folder / figure)
        cfg = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        check(cfg["n_test"] == 512 and cfg["test_fov"] == 120 and cfg["seeds"] == SEEDS,
              f"{name}: expected 512 trials, 120 degrees and seeds {SEEDS}")
        check(cfg["training"] == dict(version=2, landmarks=5, fov=120, n_train=1024,
              n_val=384, frame_epochs=18, memory_epochs=25), f"Unexpected training setup: {name}")
        summary = read_csv(folder / "summary.csv", count)
        by = read_csv(folder / "by_seed.csv", count * 3)
        table = keyed(summary, FIELDS)
        seed_table = keyed(by, ("seed",) + FIELDS)
        values = {k: [] for k in table}
        for seed in SEEDS:
            path = folder / f"trials_{seed}.npz"
            with np.load(path, allow_pickle=False) as arrays:
                check(set(arrays.files) == {"__".join(k) for k in table}, f"Trial keys: {path}")
                for k in table:
                    data = arrays["__".join(k)]
                    check(data.shape == (512,) and np.isfinite(data).all(), f"{path}: {k}")
                    mean = np.mean(data, dtype=np.float64)
                    values[k].append(mean)
                    np.testing.assert_allclose(mean, float(seed_table[(str(seed),) + k]["value"]),
                                               rtol=1e-9, atol=1e-12, err_msg=str(k))
        for k, row in table.items():
            np.testing.assert_allclose([np.mean(values[k]), np.std(values[k], ddof=1)],
                                       [float(row["mean"]), float(row["sd_across_seeds"])],
                                       rtol=1e-8, atol=1e-12, err_msg=str(k))
        combined.extend(summary)
        by_seed.extend(by)
    for name, rows, fields in (("summary.csv", combined, FIELDS),
                                ("by_seed.csv", by_seed, ("seed",) + FIELDS)):
        check(keyed(read_csv(RESULTS / name, len(rows)), fields) == keyed(rows, fields),
              f"Root {name} differs from experiment tables. Run evaluate.py on a copy.")
    print("PASS: 3 checkpoints, 9 trial archives, 1470 aggregate and 4410 seed rows.")
    protocol = json.loads((STRICT / "protocol.json").read_text(encoding="utf-8"))
    for k, v in dict(n_test=512, seeds=SEEDS, max_cues=32, blank_window=8,
                     visible_window=3, tolerance=.15, group_threshold=.8).items():
        check(protocol[k] == v, f"Unexpected protocol setting: {k}")
    for name, count in (("by_landmark", 360), ("by_view_angle", 24), ("paired_effects", 6),
                        ("time_to_stability", 16),):
        read_csv(STRICT / (name + ".csv"), count)
    require_file(STRICT / "cue_sweep.png")
    with np.load(STRICT / "example_predictions.npz", allow_pickle=False) as examples:
        check(examples["moved_5_gru"].shape == (5, 32, 5, 2), "Bad example shape")
    summary = keyed(read_csv(STRICT / "cue_summary.csv", 256), ("condition", "model", "cues"))
    cue_seeds = keyed(read_csv(STRICT / "cue_by_seed.csv", 768),
                      ("condition", "model", "seed", "cues"))
    times = keyed(read_csv(STRICT / "time_to_stability.csv", 16),
                  ("condition", "model", "endpoint"))
    cols = ("old_A", "pre_evidence", "visible", "blank_mean", "blank_last",
            "pass_rate", "visible_pass_rate")
    for cond in ("moved", "static"):
        for model in ("frame", "hold", "gru", "frozen"):
            curves, first_pass = [], {"visible": [], "retained": []}
            for seed in SEEDS:
                tag = f"{cond} / {model} / seed {seed}"
                with np.load(STRICT / f"cue_{cond}_{seed}.npz", allow_pickle=False) as raw:
                    blank, vis = raw[model + "_blank"], raw[model + "_visible"]
                    old, pre = raw[model + "_initial"], raw[model + "_pre"]
                    for data, shape in ((blank, (512, 32, 8)), (vis, (512, 32)),
                                        (old, (512,)), (pre, (512,))):
                        check(data.shape == shape and np.isfinite(data).all()
                              and (data >= 0).all(), f"Invalid errors: {tag}, expected {shape}")
                    retained = (blank < .15).all(axis=2)
                    visible = np.zeros_like(retained)
                    visible[:, 2:] = np.lib.stride_tricks.sliding_window_view(
                        vis < .15, 3, axis=1).all(axis=2)
                    for endpoint, flags, suffix in (("retained", retained, "_"),
                                                     ("visible", visible, "_visible_")):
                        first = np.where(flags.any(1), flags.argmax(1) + 1, 33)
                        np.testing.assert_array_equal(flags, raw[model + suffix + "pass"],
                                                      err_msg=f"{tag} / {endpoint}")
                        np.testing.assert_array_equal(first, raw[model + suffix + "first"],
                                                      err_msg=f"{tag} / {endpoint}")
                        first_pass[endpoint].extend(first)
                    values = np.column_stack((np.full(32, old.mean()), np.full(32, pre.mean()),
                              vis.mean(axis=0, dtype=np.float64),
                              blank.mean(axis=(0, 2), dtype=np.float64),
                              blank[:, :, -1].mean(axis=0, dtype=np.float64),
                              retained.mean(0), visible.mean(0)))
                    reported = np.array([[float(cue_seeds[cond, model, str(seed), str(k)][c])
                                          for c in cols] for k in range(1, 33)])
                    np.testing.assert_allclose(values, reported, rtol=1e-6, atol=1e-7,
                                               err_msg=f"cue_by_seed.csv / {tag}")
                    curves.append(values)
            avg = np.mean(curves, axis=0)
            reported = [[float(summary[cond, model, str(k)][c]) for c in cols]
                        for k in range(1, 33)]
            np.testing.assert_allclose(avg, reported, rtol=1e-6, atol=1e-7,
                                       err_msg=f"cue_summary.csv / {cond} / {model}")
            for endpoint, col in (("retained", -2), ("visible", -1)):
                row = times[cond, model, endpoint]
                first = np.sort(first_pass[endpoint])
                median = first[(len(first) - 1) // 2]
                hit = np.flatnonzero(avg[:, col] >= .80)
                check(int(row["model_trial_pairs"]) == len(first)
                      and abs(float(row["never_by_32"]) - (first > 32).mean()) < 1e-9
                      and row["median_first_pass"] == (str(median) if median <= 32 else ">32")
                      and row["first_80pct_count"] == (str(hit[0] + 1) if hit.size else ">32"),
                      f"time_to_stability.csv / {cond} / {model} / {endpoint}")
    print("PASS: 768 seed rows, 256 cue summaries and 16 stability endpoints.")
    print("Snapshot checks only. For full inference, run python run_protocol.py on a copy.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, AssertionError, zipfile.BadZipFile) as exc:
        sys.exit(f"FAIL: {exc}")
