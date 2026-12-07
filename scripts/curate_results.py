"""Publish a small, immutable reference report without prices or model binaries."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["report.html", "diagnostic_performance.png", "training_correlations.png",
         "metrics.csv", "cost_sensitivity.csv", "training_return_correlations.csv",
         "config.json", "data_audit.json", "split_audit.json", "source_hashes.json", "completion.json"]


def curate(source="results/initial_comparison", destination="reports/initial_comparison"):
    source, destination = ROOT / source, ROOT / destination
    if not source.resolve().is_relative_to(ROOT) or not destination.resolve().is_relative_to(ROOT):
        raise ValueError("Paths must stay inside the project")
    if destination.exists():
        raise FileExistsError(f"Reference archive already exists: {destination}")
    hashes = json.loads((source / "source_hashes.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cannot archive changed source as the original source: {name}")
    destination.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(source / name, destination / name)
    environment = json.loads((source / "environment.json").read_text(encoding="utf-8"))
    environment["executable"] = ".venv/Scripts/python.exe (original Windows run; personal path removed)"
    (destination / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    for name in hashes:
        target = destination / "original_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    raw = (ROOT / config.get("data_dir", "data/raw")).resolve()
    if not raw.is_relative_to(ROOT):
        raise ValueError("Raw snapshot must stay within the project")
    shutil.copyfile(raw / "manifest.json", destination / "raw_data_manifest.json")
    selections = {}
    for path in sorted((source / "selection").glob("*/selection.json")):
        selections[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    (destination / "model_selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    print(f"Preserved reference results: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="results/initial_comparison")
    parser.add_argument("--destination", default="reports/initial_comparison")
    args = parser.parse_args()
    curate(args.source, args.destination)
