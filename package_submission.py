"""Build a clean, lightweight submission archive excluding multi-GB raw datasets and caches.

Includes:
  - All source Python scripts, utils/, requirements.txt, and Markdown/Word primary deliverables
  - Final HTML galleries, publication PNG figures, summary.json, protocol.json, audit.json
  - Small trained weights (.pt / .pth) for CourseCNN and SpectralResUNet (excluding huge raw data/ & .npz caches)
"""
import argparse
from pathlib import Path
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
    for p in sorted((ROOT / "results").rglob("*")):
        if not p.is_file():
            continue
        rel_parts = set(p.relative_to(ROOT).parts)
        if rel_parts & EXCLUDE_DIR_PARTS:
            continue
        if p.suffix.lower() not in RESULT_KEEP_SUFFIXES:
            continue
        if not include_checkpoints and p.suffix.lower() in {".pth"}:
            continue
        if p.stat().st_size > 20 * 1024 * 1024:  # skip >20MB single blobs (e.g. DRUNet 130MB)
            continue
        files.append(p)
    return sorted(set(files))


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
    with ZipFile(args.out, "w", compression=ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, p.relative_to(ROOT).as_posix())
    print(f"Created {args.out} ({args.out.stat().st_size / (1024 * 1024):.1f} MB compressed)")


if __name__ == "__main__":
    main()
