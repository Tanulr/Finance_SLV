"""Small forecasting models with validation-only selection and frozen test fits."""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def device_info(requested="auto"):
    import torch
    available = torch.cuda.is_available()
    device = "cuda" if available and requested != "cpu" else "cpu"
    if requested == "cuda" and not available:
        raise RuntimeError("CUDA requested but unavailable")
    return {"device": device, "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda, "cuda_available": available,
            "gpu": torch.cuda.get_device_name(0) if available else None}


def _network(kind, features, parameters):
    import torch.nn as nn

    class SequenceRegressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.recurrent = nn.LSTM(features, parameters["hidden"], batch_first=True)
            self.head = nn.Sequential(nn.Dropout(parameters["dropout"]), nn.Linear(parameters["hidden"], 1))

        def forward(self, x):
            values, _ = self.recurrent(x)
            return self.head(values[:, -1]).squeeze(-1)

    if kind == "lstm":
        return SequenceRegressor()
    return nn.Sequential(nn.Linear(features, parameters["hidden"]), nn.ReLU(),
        nn.Dropout(parameters["dropout"]), nn.Linear(parameters["hidden"], 16),
        nn.ReLU(), nn.Linear(16, 1), nn.Flatten(0))


def _train_network(kind, X, sequences, y, train, validation, parameters, config, seed, device, epochs=None):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    scaler = StandardScaler().fit(X[train])
    target_mean, target_std = float(y[train].mean()), float(y[train].std())
    target_std = max(target_std, 1e-8)
    if kind == "lstm":
        shape = sequences.shape
        inputs = scaler.transform(sequences.reshape(-1, shape[-1])).reshape(shape)
    else:
        inputs = scaler.transform(X)
    inputs = np.clip(inputs, -10, 10).astype(np.float32)
    features = torch.as_tensor(inputs, device=device)
    targets = torch.as_tensor(((y - target_mean) / target_std).astype(np.float32), device=device)
    train_index = torch.as_tensor(np.flatnonzero(train), device=device)
    val_index = torch.as_tensor(np.flatnonzero(validation), device=device)
    model = _network(kind, X.shape[1], parameters).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=parameters["learning_rate"], weight_decay=0.01)
    best_loss, best_epoch, best_state, stale, history = np.inf, 0, None, 0, []
    limit = epochs if epochs is not None else config["max_epochs"]
    for epoch in range(1, limit + 1):
        model.train()
        permutation = train_index[torch.randperm(len(train_index), device=device)]
        total = 0.0
        for batch in permutation.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(features[batch])
            loss = torch.nn.functional.mse_loss(prediction, targets[batch])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite neural training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(batch)
        val_loss = np.nan
        if epochs is None:
            model.eval()
            with torch.no_grad():
                val_loss = torch.nn.functional.mse_loss(model(features[val_index]), targets[val_index]).item()
            if val_loss < best_loss - 1e-6:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
        history.append({"epoch": epoch, "train_scaled_mse": total / len(train_index), "validation_scaled_mse": val_loss})
        if epochs is None and stale >= config["patience"]:
            break
    if epochs is None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    model.eval()
    # Batch inference avoids unexpectedly large tensors when scaling the experiment.
    with torch.no_grad():
        prediction = torch.cat([model(batch) for batch in features.split(512)]).cpu().numpy()
    prediction = prediction * target_std + target_mean
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    del features, targets, model, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()
    return prediction, best_epoch, state, scaler, target_mean, target_std, history


def fit_predict(kind, X_frame, sequences, y, masks, horizon, config, folder: Path):
    start = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    X = X_frame.to_numpy(dtype=float)
    train, validation, test = (masks[k] for k in ["train", "validation", "diagnostic"])
    final_train = train | validation
    candidates = []
    chosen = {}
    seed_predictions = {}
    if kind in ["zero", "historical_mean", "momentum"]:
        if kind == "zero":
            val_prediction, test_prediction = np.zeros(validation.sum()), np.zeros(test.sum())
        elif kind == "historical_mean":
            val_prediction = np.full(validation.sum(), y[train].mean())
            test_prediction = np.full(test.sum(), y[final_train].mean())
        else:
            column = "slv_return_lag_0" if horizon == 1 else f"slv_momentum_{horizon}"
            values = X_frame[column].to_numpy()
            val_prediction, test_prediction = values[validation], values[test]
        chosen = {"kind": kind, "validation_training_mean": float(y[train].mean()),
                  "final_training_mean": float(y[final_train].mean())}
        joblib.dump(chosen, folder / "baseline.joblib")
    elif kind in ["ar_ridge", "ridge", "boosted_trees"]:
        if kind == "ar_ridge":
            columns = [c for c in X_frame if c.startswith("slv_return_lag_")]
            X = X_frame[columns].to_numpy()
        else:
            columns = list(X_frame)
        if kind == "boosted_trees":
            estimators = [HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=leaves,
                min_samples_leaf=80, l2_regularization=10, learning_rate=0.04,
                early_stopping=False, random_state=7) for leaves in [7, 15]]
        else:
            estimators = [make_pipeline(StandardScaler(), Ridge(alpha=a)) for a in [1, 100, 1000]]
        best_loss, selected = np.inf, None
        for estimator in estimators:
            estimator.fit(X[train], y[train])
            prediction = estimator.predict(X[validation])
            mse = float(np.mean((prediction - y[validation]) ** 2))
            candidates.append({"parameters": str(estimator), "validation_mse": mse})
            if mse < best_loss:
                best_loss, selected, val_prediction = mse, clone(estimator), prediction
        selected.fit(X[final_train], y[final_train])
        test_prediction = selected.predict(X[test])
        joblib.dump({"estimator": selected, "features": columns}, folder / "model.joblib")
        chosen = {"parameters": str(selected), "features": columns}
    elif kind in ["mlp", "lstm"]:
        import torch
        device = device_info(config["device"])["device"]
        best_loss = np.inf
        for hidden in [16, 32]:
            parameters = {"hidden": hidden, "dropout": 0.2, "learning_rate": 0.001}
            validation_predictions, best_epochs = [], []
            for seed in config["seeds"]:
                result = _train_network(kind, X, sequences, y, train, validation, parameters, config, seed, device)
                prediction, epoch, _, _, _, _, history = result
                validation_predictions.append(prediction[validation])
                best_epochs.append(epoch)
                pd.DataFrame(history).to_csv(folder / f"selection_hidden{hidden}_seed{seed}.csv", index=False)
            prediction = np.mean(validation_predictions, axis=0)
            mse = float(np.mean((prediction - y[validation]) ** 2))
            candidates.append({"parameters": parameters, "validation_mse": mse, "best_epochs": best_epochs})
            if mse < best_loss:
                best_loss, val_prediction = mse, prediction
                chosen = {"parameters": parameters, "refit_epochs": max(1, int(np.median(best_epochs))),
                          "features": list(X_frame), "device": device, "seeds": config["seeds"]}
        final_predictions = []
        for seed in config["seeds"]:
            result = _train_network(kind, X, sequences, y, final_train, validation,
                chosen["parameters"], config, seed, device, epochs=chosen["refit_epochs"])
            prediction, _, state, scaler, mean, std, history = result
            final_predictions.append(prediction[test])
            seed_predictions[str(seed)] = prediction[test]
            torch.save({"state_dict": state, "kind": kind, "parameters": chosen["parameters"],
                "feature_count": X.shape[1], "sequence_length": config["sequence_length"]}, folder / f"seed{seed}.pt")
            joblib.dump({"scaler": scaler, "target_mean": mean, "target_std": std,
                         "features": list(X_frame)}, folder / f"seed{seed}_preprocessing.joblib")
            pd.DataFrame(history).to_csv(folder / f"refit_seed{seed}.csv", index=False)
        test_prediction = np.mean(final_predictions, axis=0)
    else:
        raise ValueError(f"Unknown model {kind}")
    metadata = {"chosen": chosen, "candidates": candidates, "elapsed_seconds": time.perf_counter() - start,
                "selection_rule": "Minimum validation forecast MSE; fixed zero trading threshold"}
    (folder / "selection.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return val_prediction, test_prediction, metadata, seed_predictions
