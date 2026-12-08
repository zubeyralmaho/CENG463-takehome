#!/usr/bin/env python3
"""Build the submission archive dist/CENG463_Midterm_<StudentID>.zip (does NOT submit anything).

Cross-platform (standard library only):  python make_zip.py

Run it after the report PDF has been compiled. It refuses to build when the report PDF or the
test-evaluation log is missing, and warns when placeholders are still in the report.
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDENT_ID = "300201023"
NAME = f"CENG463_Midterm_{STUDENT_ID}"
INCLUDE_DIRS = ["report", "src", "results", "data"]
INCLUDE_FILES = ["requirements.txt", "run_all.sh", "make_zip.py", "README.md", "LINK.txt"]
SKIP_SUFFIXES = {".aux", ".log", ".out", ".toc", ".bbl", ".blg", ".pyc", ".fls", ".fdb_latexmk", ".gz"}
SKIP_NAMES = {".DS_Store", "__pycache__"}


def wanted(path: Path) -> bool:
    return not (set(path.parts) & SKIP_NAMES) and path.suffix not in SKIP_SUFFIXES


def main() -> int:
    pdf = ROOT / "report" / "main.pdf"
    tex = ROOT / "report" / "main.tex"
    if not pdf.exists():
        print("ERROR: report/main.pdf is missing - compile the report first."); return 1
    if not (ROOT / "results" / "artifacts" / "TEST_EVALUATION_LOG.json").exists():
        print("ERROR: results/artifacts/TEST_EVALUATION_LOG.json is missing - run the pipeline first."); return 1

    problems = []
    src = tex.read_text(encoding="utf-8")
    n_open = len(re.findall(r"^% >>> WRITE HERE:", src, flags=re.M))
    if n_open:
        problems.append(f"{n_open} place(s) in report/main.tex still carry a '>>> WRITE HERE' marker (no text yet)")
    if "[ADD REPOSITORY LINK]" in src:
        problems.append("the repository link placeholder (\\repolink) is still in report/main.tex")
    if "[ADD LINK HERE]" in (ROOT / "LINK.txt").read_text(encoding="utf-8"):
        problems.append("LINK.txt still contains the placeholder")
    if pdf.stat().st_mtime < tex.stat().st_mtime:
        problems.append("report/main.pdf is older than report/main.tex - recompile the report")
    for p in problems:
        print("WARNING:", p)

    files = [f for d in INCLUDE_DIRS for f in sorted((ROOT / d).rglob("*")) if f.is_file() and wanted(f)]
    files += [ROOT / f for f in INCLUDE_FILES if (ROOT / f).exists()]

    out = ROOT / "dist" / f"{NAME}.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f"{NAME}/{f.relative_to(ROOT).as_posix()}")
        z.write(pdf, f"{NAME}/{NAME}_report.pdf")  # report PDF also at the top level
    print(f"Built {out.relative_to(ROOT)}: {len(files) + 1} files, {out.stat().st_size / 1e6:.1f} MB")
    print("READY TO SUBMIT" if not problems else "NOT READY: fix the warnings above, then run again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
