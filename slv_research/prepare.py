"""Export feature tables and purged labels from a verified local price snapshot."""
import json
from datetime import datetime, timezone

from .data import ROOT, load_prices, split_masks
from .experiment import _prepare


def export_features(config, output=None):
    folder = ROOT / (output or f"data/processed/{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}")
    if not folder.resolve().is_relative_to(ROOT):
        raise ValueError("Output must stay inside the project")
    prices, audit = load_prices(config)
    features, _, labels = _prepare(prices, config)
    folder.mkdir(parents=True, exist_ok=False)
    for name in config["feature_sets"]:
        columns = [c for c in features if c.startswith("slv_") and "_corr_" not in c] if name == "slv" else list(features)
        features[columns].to_csv(folder / f"features_{name}.csv", index_label="signal_date")
    for horizon, frame in labels.items():
        frame = frame.copy()
        frame["split"] = "purged"
        for name, mask in split_masks(frame.index, frame, config).items():
            frame.loc[mask, "split"] = name
        frame.to_csv(folder / f"labels_h{horizon}.csv", index_label="signal_date")
    (folder / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Exported {len(features)} rows; lockbox excluded: {folder}", flush=True)
    return folder
