"""Run all bundled checks without retraining or overwriting experiment results."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CHECKS = (
    "environment.py",
    "verify_results.py",
    "check_submission.py",
    "verify_strict.py",
    "verify_representation.py",
    "verify_pose_ablation.py",
    "rsc_v2/verify.py",
)


def main():
    for script in CHECKS:
        print(f"Checking {script}", flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / script)], cwd=ROOT, check=True)
    print(f"All {len(CHECKS)} checks passed.")


if __name__ == "__main__":
    main()
