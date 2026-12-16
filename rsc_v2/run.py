"""One command to retrain (optional), replay the five experiments, verify and plot."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=HERE/"replay")
    ap.add_argument("--train",action="store_true",help="Train all checkpoints in the new output folder")
    ap.add_argument("--cpu",action="store_true",help="Use CPU for training as well as evaluation")
    ap.add_argument("--quick",action="store_true",help="One weight seed and 32 test scenes, for testing only")
    args=ap.parse_args()
    dest=args.out.resolve()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        ap.error("Choose a new or empty --out directory.")
    if args.quick and args.train:
        ap.error("--quick only replays existing weights.")
    dest.mkdir(exist_ok=True,parents=True)

    def call(name,*extra):
        subprocess.run([sys.executable,"-B",str(HERE/name),"--out",str(dest),*extra],check=True)
    if args.train:
        opts=["--device","cpu"] if args.cpu else []
        call("fit.py",*opts)
        call("motion.py",*opts)
    opts=["--weights",str(dest if args.train else HERE)]
    call("experiments.py",*opts,*(["--n","32","--seeds","7"] if args.quick else []))
    call("verify.py",*opts)
    call("figures.py")
    print("Completed. See",dest)


if __name__=="__main__":
    main()
