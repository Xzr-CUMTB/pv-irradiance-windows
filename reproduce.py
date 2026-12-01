"""Recompute the physical experiments and the calibrated decision replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).absolute().parent
A = Path("P07/A_radiation")
OUT = Path("outputs/P07/A")


def run(script, *args):
    command = [sys.executable, "-B", "-X", "utf8", str(script), *map(str, args)]
    subprocess.run(command, cwd=ROOT, check=True)


def verify_checkpoints():
    for directory in (A / "models", Path("P06/star")):
        folder = ROOT / directory
        checksums = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        for file, expected in checksums.items():
            actual = sha256((folder / file).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Checkpoint hash mismatch: {directory / file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-only", action="store_true")
    parser.add_argument("--train", action="store_true",
                        help="Fit newly trained models in a separate output folder before replaying")
    args = parser.parse_args()
    if args.physical_only and args.train:
        parser.error("--train applies to the decision replay")
    if not (ROOT / OUT / "acquisition_attempts.csv").is_file():
        parser.error("Run python fetch_inputs.py first.")
    run(Path("P06/radiation/prepare.py"))
    run(A/"prepare_minutes.py")
    run(A/"clock_probe.py", "--offline")
    run(A/"windows.py")
    run(A/"bridge.py")
    run(A/"test_mechanism.py")
    if args.physical_only:
        return
    verify_checkpoints()
    run(A/"test_online.py")
    replay_out = OUT / "retrained" if args.train else OUT
    models = replay_out / "models" if args.train else A / "models"
    sites = A / "online_external_sites.json"
    for lag in (0, 2, 5):
        output = replay_out if lag == 0 else replay_out / f"lag_{lag}"
        training = ["--train"] if args.train and lag == 0 else []
        run(A/"online.py", "--models", models, "--out", output,
            "--external-sites", sites, "--lag", lag, *training)
    run(A/"online_audit.py", "--out", replay_out)


if __name__ == "__main__":
    main()
