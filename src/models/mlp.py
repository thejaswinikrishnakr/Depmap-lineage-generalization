"""Multi-task MLP with validation-only tuning.

One network maps the split's features (expr, or expr + binary mutations) to all of the split's
targets at once. Training follows the same rules as the Elastic Net runs:
  - only X, Y and M from a Dataset are used; `lineage` is never read
  - the loss is MSE over *observed* labels only (M == True); missing labels are masked
  - hyperparameters and the early-stopping epoch are chosen on the validation lines only
  - the selected training-only fit is kept (no refit on train + val), as for Elastic Net

Selection criterion: mean over targets of the per-target observed validation MSE (the
Elastic Net criterion, averaged because one network serves all targets). Ties prefer the
earlier grid entry, so list the grid from simpler to more complex.

    model = MLPModel(seed=split.seed).fit(train, val)
    pred = model.predict(test)              # (n_lines, n_targets) float32
"""
from __future__ import annotations

import itertools
import time
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.preprocess import Dataset

# Small fixed grid, the same for every split. Ordered from simpler to more complex.
DEFAULT_GRID = {
    "hidden": [[512], [1024, 256]],
    "dropout": [0.2, 0.5],
    "weight_decay": [1e-4, 1e-3],
    # 1e-3 kills every ReLU in the last hidden layer of [1024, 256] within one epoch on the
    # real data (constant output = training mean); 1e-4 trains it. Try both for every network.
    "lr": [1e-4, 1e-3],
}


# Below this prediction spread (Chronos units) a candidate is flagged as collapsed.
COLLAPSE_SD = 1e-3


def expand_grid(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def masked_mse(pred, y, m):
    """Mean squared error over observed entries (torch tensors; m is 0/1 float)."""
    return ((pred - y) ** 2 * m).sum() / m.sum().clamp(min=1.0)


def per_target_val_mse(pred: np.ndarray, Y: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Observed MSE per target column (NaN for a column with no observed labels)."""
    n = M.sum(0)
    se = np.where(M, (pred.astype(np.float64) - Y) ** 2, 0.0).sum(0)
    return np.where(n > 0, se / np.maximum(n, 1), np.nan)


class MLPModel:
    def __init__(self, seed: int = 0, grid: dict | None = None, batch_size: int = 128,
                 max_epochs: int = 300, patience: int = 20, min_delta: float = 0.0,
                 device: str = "auto", deterministic: bool = True):
        self.seed = int(seed)
        self.grid = expand_grid(grid if grid is not None else DEFAULT_GRID)
        if not self.grid:
            raise ValueError("empty hyperparameter grid")
        for c in self.grid:
            unknown = set(c) - {"hidden", "dropout", "weight_decay", "lr"}
            if unknown:
                raise ValueError(f"unknown grid keys: {sorted(unknown)}")
            if not all(int(h) == h and h > 0 for h in c["hidden"]):
                raise ValueError("hidden must be a list of positive integers")
            if not 0 <= c["dropout"] < 1 or c["weight_decay"] < 0 or c["lr"] <= 0:
                raise ValueError(f"invalid hyperparameters: {c}")
        if batch_size < 1 or max_epochs < 1 or patience < 1:
            raise ValueError("batch_size, max_epochs and patience must be >= 1")
        self.batch_size, self.max_epochs = int(batch_size), int(max_epochs)
        self.patience, self.min_delta = int(patience), float(min_delta)
        self.device_name, self.deterministic = device, bool(deterministic)
        self.fitted_ = False

    # ------------------------------------------------------------------ helpers
    def _device(self):
        import torch
        if self.device_name == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device_name)

    def _build(self, n_in: int, n_out: int, cfg: dict, init_bias: np.ndarray):
        import torch
        from torch import nn
        layers, width = [], n_in
        for h in cfg["hidden"]:
            layers += [nn.Linear(width, int(h)), nn.ReLU(), nn.Dropout(cfg["dropout"])]
            width = int(h)
        out = nn.Linear(width, n_out)
        with torch.no_grad():                    # start from the observed training mean
            out.bias.copy_(torch.as_tensor(init_bias))
        layers.append(out)
        return nn.Sequential(*layers)

    def _predict_with(self, net, X: np.ndarray) -> np.ndarray:
        import torch
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                xb = torch.as_tensor(X[i:i + 1024], device=self.device_)
                out.append(net(xb).float().cpu().numpy())
        if not out:
            return np.zeros((0, net[-1].out_features), np.float32)
        return np.concatenate(out).astype(np.float32)

    def _train_one(self, k: int, cfg: dict, train: "Dataset", val: "Dataset", init_bias):
        import torch
        torch.manual_seed(self.seed * 1000 + k)
        dev = self.device_
        net = self._build(train.X.shape[1], train.Y.shape[1], cfg, init_bias).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        X = torch.as_tensor(train.X, device=dev)
        Y = torch.as_tensor(train.Y, device=dev)
        M = torch.as_tensor(train.M.astype(np.float32), device=dev)
        gen = torch.Generator().manual_seed(self.seed * 1000 + k)
        n = len(X)
        best = dict(val_mse=np.inf, epoch=-1, state=None)
        history, bad = [], 0
        for epoch in range(self.max_epochs):
            net.train()
            perm = torch.randperm(n, generator=gen).to(dev)
            total = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                if M[idx].sum() == 0:
                    continue
                loss = masked_mse(net(X[idx]), Y[idx], M[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += float(loss) * len(idx)
            vp = self._predict_with(net, val.X)
            v = float(np.nanmean(per_target_val_mse(vp, val.Y, val.M)))
            if not np.isfinite(v):
                raise ValueError(f"non-finite validation loss for {cfg} at epoch {epoch}")
            history.append((epoch, total / n, v))
            if v < best["val_mse"] - self.min_delta:
                best = dict(val_mse=v, epoch=epoch,
                            state={kk: t.detach().clone() for kk, t in net.state_dict().items()})
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best["state"])
        # Spread of the selected epoch's predictions across validation lines, averaged over
        # targets. ~0 means a collapsed network that predicts the same value for every line.
        best["val_pred_sd"] = float(self._predict_with(net, val.X).std(0).mean()) if len(val.X) > 1 else float("nan")
        return net, best, history

    # ------------------------------------------------------------------ interface
    def fit(self, train: "Dataset", val: "Dataset") -> "MLPModel":
        import torch
        if train.X.shape[1] != val.X.shape[1] or train.Y.shape[1] != val.Y.shape[1]:
            raise ValueError("train/val feature or target dimensions differ")
        if list(train.target_names) != list(val.target_names):
            raise ValueError("train/val target lists differ")
        if (val.M.sum(0) == 0).all():
            raise ValueError("no observed validation labels")
        if self.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        self.device_ = self._device()
        n_obs = train.M.sum(0)
        init_bias = np.where(n_obs > 0, np.where(train.M, train.Y, 0).sum(0) / np.maximum(n_obs, 1),
                             0.0).astype(np.float32)
        t0 = time.time()
        self.candidates_, best = [], None
        for k, cfg in enumerate(self.grid):
            t = time.time()
            net, res, hist = self._train_one(k, cfg, train, val, init_bias)
            self.candidates_.append(dict(index=k, **cfg, val_mse=res["val_mse"],
                                         best_epoch=res["epoch"], epochs_run=len(hist),
                                         val_pred_sd=res["val_pred_sd"],
                                         collapsed=bool(res["val_pred_sd"] < COLLAPSE_SD),
                                         seconds=round(time.time() - t, 1)))
            if best is None or res["val_mse"] < best[1]["val_mse"]:   # ties keep earlier entry
                best = (k, res, net, hist)
            else:
                del net
        k, res, self.net_, self.history_ = best
        self.choice_, self.best_val_mse_, self.best_epoch_ = k, res["val_mse"], res["epoch"]
        self.n_features_, self.n_targets_ = train.X.shape[1], train.Y.shape[1]
        self.fit_seconds_ = round(time.time() - t0, 1)
        self.fitted_ = True
        return self

    def predict(self, data: "Dataset") -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("call fit() first")
        if data.X.shape[1] != self.n_features_:
            raise ValueError(f"expected {self.n_features_} features, got {data.X.shape[1]}")
        return self._predict_with(self.net_, data.X)

    def summary(self) -> dict:
        """Logged per split by run_experiment (as `model_summary` in the splits CSV)."""
        return dict(seed=self.seed, device=str(self.device_), choice=self.choice_,
                    selected=self.grid[self.choice_], best_val_mse=self.best_val_mse_,
                    best_epoch=self.best_epoch_, batch_size=self.batch_size,
                    max_epochs=self.max_epochs, patience=self.patience,
                    fit_seconds=self.fit_seconds_, candidates=self.candidates_)
