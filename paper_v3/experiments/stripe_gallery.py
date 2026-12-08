"""Download, restore and verify all 120 stripe cases, then render the gallery and metrics."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bsds-archive", type=Path, help="Use a local official BSDS500 tar or tgz")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = root / "results/my_stripe_collection"
    archive_args = ["--bsds-archive", str(args.bsds_archive.resolve())] if args.bsds_archive else []
    report_args = ["--report-dir", str(out / "metrics")]
    steps = (("bricker", []), ("rifle", []), ("synthetic", archive_args), ("render", []),
             ("metrics", report_args), ("metric_figures", report_args))
    env = os.environ.copy()
    for key, value in (("OPENBLAS_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "2"),
                       ("MKL_THREADING_LAYER", "SEQUENTIAL"), ("USE_PYTORCH_KERNEL_CACHE", "0")):
        env.setdefault(key, value)
    for name, options in steps:
        module = "paper_v3.experiments.stripe_gallery_" + name
        print(f"Running {module}", flush=True)
        result = subprocess.run([sys.executable, "-m", module, *options], cwd=root, env=env)
        if result.returncode:
            sys.exit(result.returncode)
    print(out / "index.html")
    print(out / "metrics")


if __name__ == "__main__":
    main()
