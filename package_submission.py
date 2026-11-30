"""Build a clean, lightweight submission archive excluding multi-GB raw datasets and caches.

Includes:
  - All source Python scripts, utils/, requirements.txt, and Markdown/Word primary deliverables
  - Final HTML galleries, publication PNG figures, summary.json, protocol.json, audit.json
  - Small trained weights (.pt / .pth) for CourseCNN and SpectralResUNet (excluding huge raw data/ & .npz caches)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent

INCLUDE_TOP_DOCS = (
    "README.md",
    "ACADEMIC_PAPER_FULL.md",
    "paper_manuscript.tex",
    "EXPERIMENT_COMPENDIUM.html",
    "PAPER_FINAL_REPORT.md",
    "FINAL_REPORT.md",
    "EXTREME_OPTIMIZATION.md",
    "OPTIMIZATION_REVIEW.md",
    "COURSE_MAINLINE.md",
    "EXPERIMENT_VERIFICATION.md",
    "PROJECT_REVIEW.md",
    "requirements.txt",
    "课程论文_数字信号处理与CNN图像条纹与莫尔纹去除.docx",
    "答辩汇报_数字信号处理与CNN图像去条纹与去莫尔纹.pptx",
    "项目最终实现与汇报详解.docx",
)

RESULT_KEEP_SUFFIXES = {".md", ".html", ".json", ".png", ".jpg", ".pt", ".pth"}
EXCLUDE_DIR_PARTS = {
    "__pycache__", ".git", "training_cache", "training_crops", "training_crops_v2",
    "cases", "cases_256", "cases_512", "test", "validation", "controls", "samples",
    "cli_course", "cli_drunet", "cli_check", "captures",
}


SAMPLE = Path("results/cubic/examples/CV/input.jpg")
BASE_WEIGHT = Path("results/checkpoints/course_cnn.pth")


def collect_files(include_checkpoints: bool = False):
    files = []
    for name in INCLUDE_TOP_DOCS:
        p = ROOT / name
        if p.is_file():
            files.append(p)
    for p in sorted(ROOT.glob("*.py")):
        files.append(p)
    for p in sorted((ROOT / "utils").glob("*.py")):
        files.append(p)
    files.extend((ROOT / "data").rglob("*.json"))
    files.extend(p for p in (ROOT / "third_party").rglob("*") if p.is_file() and
                 (p.suffix in {".py", ".md", ".json"} or p.name == "LICENSE"))
    files.extend((ROOT / "results/moire_strength/test").glob("*/scores.json"))
    files.extend((ROOT / "results/paper_extension/v2_universality/cases_256").glob("scene_*.json"))
    files.extend((ROOT / "report_assets").glob("*.png"))
    files.extend([ROOT / SAMPLE, ROOT / BASE_WEIGHT,
                  ROOT / "results/paper_extension/v2_universality/run_v2_universality_study.py.txt"])
    files.extend(ROOT.glob("kodim*.png"))
    for p in sorted((ROOT / "results").rglob("*")):
        if not p.is_file():
            continue
        rel_parts = set(p.relative_to(ROOT).parts)
        if p.is_relative_to(ROOT / "results/paper_extension/reruns"):
            continue
        if rel_parts & EXCLUDE_DIR_PARTS:
            continue
        if p.suffix.lower() not in RESULT_KEEP_SUFFIXES:
            continue
        if not include_checkpoints and p.suffix.lower() in {".pth"}:
            continue
        if p.stat().st_size > 20 * 1024 * 1024:  # skip >20MB single blobs (e.g. DRUNet 130MB)
            continue
        files.append(p)
    files = set(files)
    for page in [p for p in files if p.suffix == ".html"]:
        html = page.read_text(encoding="utf-8")
        for ref in re.findall(r'''(?:href|src)=["']([^"']+)["']''', html):
            url = urlsplit(ref)
            if url.scheme or url.netloc or not url.path:
                continue
            target = (page.parent / unquote(url.path)).resolve()
            if target.is_relative_to(ROOT) and target.is_file():
                files.add(target)
        # The final and extreme galleries construct PNG URLs from their case records.
        for folder in set(re.findall(r'"artifacts"\s*:\s*"(cases/[^"]+)"', html)):
            target = (page.parent / folder).resolve()
            if target.is_relative_to(ROOT):
                files.update(target.glob("*.png"))
    return sorted(files)


def build_archive(destination, files):
    destination = destination.resolve()
    if destination.suffix.lower() != ".zip":
        raise ValueError("Choose a .zip output path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".submission-") as temp:
        work = Path(temp)
        archive = work / "submission.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as out:
            for source in files:
                out.write(source, source.relative_to(ROOT).as_posix())
        extracted = work / "project"
        with ZipFile(archive) as packed:
            packed.extractall(extracted)
        output = work / "smoke-output"
        subprocess.run([sys.executable, "restore_rank2.py", "--noisy", str(SAMPLE),
                        "--out", str(output)], cwd=extracted, check=True,
                       env={k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"})
        from PIL import Image
        info = json.loads((output / "inference.json").read_bytes())
        with Image.open(extracted / SAMPLE) as photo, Image.open(output / "restored.png") as restored:
            restored.load()
            if restored.size != photo.size or restored.mode != "RGB" or info["weight_file"] != "D_511.pt":
                raise ValueError("Packaged CourseCNN failed its end-to-end smoke test")
        archive.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "submission_lightweight.zip")
    parser.add_argument("--dry-run", action="store_true", help="Print file count and estimated size without writing zip")
    args = parser.parse_args()

    files = collect_files()
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    print(f"Selected {len(files)} files ({total_mb:.1f} MB uncompressed)")
    if args.dry_run:
        return
    build_archive(args.out, files)
    print(f"Created {args.out} ({args.out.stat().st_size / (1024 * 1024):.1f} MB compressed)")


if __name__ == "__main__":
    main()
