"""Reproduce all three experiments and verify the saved results with the bundled weights."""
import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    project = Path(__file__).resolve().parent
    for script in ("evaluate.py", "strict_protocol.py", "representation_analysis.py",
                   "pose_ablation.py", "verify_results.py", "verify_strict.py",
                   "verify_representation.py", "verify_pose_ablation.py"):
        subprocess.run([sys.executable,str(project/script)],cwd=str(project),check=True)
