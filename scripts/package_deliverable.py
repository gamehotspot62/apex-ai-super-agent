"""Packages the complete APEX project into a clean, deployment-ready ZIP archive."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ZIP = ROOT / "APEX_AI_Super_Agent_Deliverable.zip"

EXCLUDE_DIRS = {".venv", "__pycache__", ".pytest_cache", ".git", "backups"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tmp"}


def main() -> None:
    if OUTPUT_ZIP.exists():
        OUTPUT_ZIP.unlink()

    file_count = 0
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
            for fn in filenames:
                fp = Path(dirpath) / fn
                if fp == OUTPUT_ZIP or fp.suffix in EXCLUDE_SUFFIXES:
                    continue
                rel = fp.relative_to(ROOT)
                zf.write(fp, arcname=str(Path("apex") / rel))
                file_count += 1

    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Created {OUTPUT_ZIP} ({file_count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
