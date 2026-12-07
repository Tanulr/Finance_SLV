"""Measure the workspace and build a small, explicitly allowlisted GitHub ZIP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = [".gitignore", ".gitattributes", "AGENTS.md", "README.md", "requirements.txt",
              "requirements-lock.txt", "constraints.txt", "pyproject.toml", "data/README.md"]
DIRECTORIES = [".github", "config", "reports", "scripts", "slv_research", "tests"]
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".cache", ".tmp", ".venv", ".git"}


def repository_files():
    files = [ROOT / name for name in ROOT_FILES]
    for name in DIRECTORIES:
        files.extend(p for p in (ROOT / name).rglob("*") if p.is_file()
                     and not EXCLUDED_PARTS.intersection(p.relative_to(ROOT).parts))
    files = sorted(set(files))
    for path in files:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Missing or linked repository file: {path}")
        if path.stat().st_size >= 50 * 1024 ** 2:
            raise ValueError(f"Repository file is at least 50 MiB: {path}")
    return files


def measure():
    sizes = {}
    for child in ROOT.iterdir():
        if child.name == ".git":
            continue
        sizes[child.name] = child.stat().st_size if child.is_file() else sum(
            p.stat().st_size for p in child.rglob("*") if p.is_file() and not p.is_symlink())
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", action="store_true", help="Create dist/SLV_Project-github.zip; never overwrite")
    args = parser.parse_args()
    files = repository_files()
    sizes = measure()
    result = {"workspace_bytes_excluding_git": sum(sizes.values()), "folders_and_root_files_bytes": sizes,
              "repository_bytes": sum(p.stat().st_size for p in files), "repository_file_count": len(files),
              "files": {p.relative_to(ROOT).as_posix(): p.stat().st_size for p in files}}
    destination = ROOT / "dist"
    destination.mkdir(exist_ok=True)
    if args.zip:
        archive = destination / "SLV_Project-github.zip"
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as zipped:
            for path in files:
                zipped.write(path, arcname=path.relative_to(ROOT).as_posix())
        result["zip_bytes"] = archive.stat().st_size
        print(f"Created {archive}")
    (destination / "repository_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Local workspace: {result['workspace_bytes_excluding_git'] / 1024 ** 3:.3f} GiB")
    print(f"GitHub files: {result['repository_bytes'] / 1024 ** 2:.3f} MiB ({len(files)} files)")
    if args.zip:
        print(f"Compressed ZIP: {result['zip_bytes'] / 1024 ** 2:.3f} MiB")


if __name__ == "__main__":
    main()
