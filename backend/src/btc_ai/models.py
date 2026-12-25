"""Modèles comparés : quatre familles d'arbres et quatre réseaux de neurones, avec la même interface.

Chacun estime trois issues exclusives d'un plan : SL touché, délai écoulé, TP touché.
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

TREE_MODELS = ("xgboost", "lightgbm", "catboost", "random_forest")
DEEP_MODELS = ("lstm", "gru", "tcn", "transformer")
TITLES = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost", "random_forest": "Random Forest", "lstm": "LSTM",
          "gru": "GRU", "tcn": "TCN", "transformer": "Transformer"}


def cores(threads: int) -> int:
    return threads or os.cpu_count() or 1


class TreeModel:
    """Réglages volontairement prudents : le signal est faible, le surapprentissage est le principal danger."""
    uses_sequence = False

    def __init__(self, kind: str, threads: int = 0, seed: int = 7) -> None:
        self.kind, self.threads, self.seed = kind, cores(threads), seed

    def _new(self):
        n, seed = self.threads, self.seed
        if self.kind == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(objective="multi:softprob", n_estimators=220, max_depth=4, learning_rate=0.03, subsample=0.7,
                                 colsample_bytree=0.4, min_child_weight=40, reg_lambda=10, tree_method="hist", n_jobs=n, random_state=seed)
        if self.kind == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(objective="multiclass", n_estimators=220, num_leaves=15, learning_rate=0.03, subsample=0.7, subsample_freq=1,
                                  colsample_bytree=0.4, min_child_samples=200, reg_lambda=10, n_jobs=n, random_state=seed, verbose=-1)
        if self.kind == "catboost":
            from catboost import CatBoostClassifier
            return CatBoostClassifier(loss_function="MultiClass", iterations=300, depth=4, learning_rate=0.04, l2_leaf_reg=20, rsm=0.4,
                                      thread_count=n, random_seed=seed, verbose=False, allow_writing_files=False)
        return RandomForestClassifier(n_estimators=250, max_depth=9, min_samples_leaf=60, max_features=0.2, max_samples=0.5,
                                      n_jobs=n, random_state=seed)

    def fit(self, x: np.ndarray, seq: np.ndarray | None, y: np.ndarray, w: np.ndarray) -> TreeModel:
        self.median = np.nan_to_num(np.nanmedian(x, axis=0))
        self.model = self._new().fit(self._prepare(x), y.astype(int), sample_weight=w)
        return self

    def _prepare(self, x: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(x), self.median, x) if self.kind == "random_forest" else x

    def predict(self, x: np.ndarray, seq: np.ndarray | None = None) -> np.ndarray:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(self.model.predict_proba(self._prepare(x)), float)

    def importance(self) -> np.ndarray:
        raw = np.asarray(self.model.feature_importances_, float)
        return raw / raw.sum() if raw.sum() > 0 else raw


def _network(kind: str, channels: int, static: int, hidden: int = 32):
    import torch
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if kind in ("lstm", "gru"):
                self.core = (nn.LSTM if kind == "lstm" else nn.GRU)(channels, hidden, batch_first=True)
            elif kind == "tcn":
                self.first = nn.Conv1d(channels, hidden, 1)
                self.blocks = nn.ModuleList(nn.Conv1d(hidden, hidden, 3, dilation=d) for d in (1, 2, 4, 8, 16))
            else:
                self.first = nn.Linear(channels, hidden)
                self.position = nn.Parameter(torch.zeros(1, 64, hidden))
                layer = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, dropout=0.2, batch_first=True, norm_first=True)
                self.core = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.side = nn.Sequential(nn.Linear(static, hidden), nn.ReLU(), nn.Dropout(0.3))
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

        def forward(self, seq, stat):
            if kind in ("lstm", "gru"):
                encoded = self.core(seq)[0][:, -1]
            elif kind == "tcn":
                z = self.first(seq.transpose(1, 2))
                for block in self.blocks:
                    # Remplissage à gauche seulement : la convolution ne voit jamais la suite.
                    z = z + torch.relu(block(nn.functional.pad(z, (2 * block.dilation[0], 0))))
                encoded = z[:, :, -1]
            else:
                encoded = self.core(self.first(seq) + self.position[:, :seq.shape[1]])[:, -1]
            return self.head(torch.cat([encoded, self.side(stat)], dim=1))
    return Encoder()


class DeepModel:
    """Réseau compact sur 64 bougies de 15 min, plus les variables tabulaires standardisées."""
    uses_sequence = True

    def __init__(self, kind: str, threads: int = 0, seed: int = 7, epochs: int = 8, max_samples: int = 24_000) -> None:
        self.kind, self.threads, self.seed, self.epochs, self.max_samples = kind, cores(threads), seed, epochs, max_samples

    def _static(self, x: np.ndarray) -> np.ndarray:
        z = (np.where(np.isnan(x), self.mean, x) - self.mean) / self.std
        return np.clip(z, -5, 5).astype("float32")

    def fit(self, x: np.ndarray, seq: np.ndarray, y: np.ndarray, w: np.ndarray) -> DeepModel:
        import torch
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        if len(y) > self.max_samples:  # les plus récents : le marché change
            x, seq, y, w = (a[-self.max_samples:] for a in (x, seq, y, w))
        self.mean = np.nan_to_num(np.nanmean(x, axis=0))
        self.std = np.nan_to_num(np.nanstd(x, axis=0), nan=1.0)
        self.std[self.std < 1e-6] = 1.0
        # Les 15 % les plus récents servent à arrêter l'apprentissage, jamais à évaluer le modèle.
        cut = int(len(y) * 0.85)
        data = [torch.from_numpy(a) for a in (seq.astype("float32"), self._static(x), y.astype("int64"), w.astype("float32"))]
        net = _network(self.kind, seq.shape[2], x.shape[1])
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        loss_of = torch.nn.CrossEntropyLoss(reduction="none")
        best, best_state, patience = np.inf, None, 0
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            net.train()
            for batch in torch.randperm(cut, generator=generator).split(256):
                optimizer.zero_grad()
                loss = (loss_of(net(data[0][batch], data[1][batch]), data[2][batch]) * data[3][batch]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            net.eval()
            with torch.no_grad():
                score = float(loss_of(net(data[0][cut:], data[1][cut:]), data[2][cut:]).mean())
            if score < best - 1e-4:
                best, patience = score, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                patience += 1
                if patience >= 2:
                    break
        self.shape = (seq.shape[2], x.shape[1])
        self.state = {k: v.numpy() for k, v in (best_state or net.state_dict()).items()}
        return self

    def predict(self, x: np.ndarray, seq: np.ndarray) -> np.ndarray:
        import torch
        net = _network(self.kind, *self.shape)
        net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in self.state.items()})
        net.eval()
        stat, out = self._static(x), []
        with torch.no_grad():
            for i in range(0, len(x), 4096):
                logits = net(torch.from_numpy(seq[i:i + 4096].astype("float32")), torch.from_numpy(stat[i:i + 4096]))
                out.append(torch.softmax(logits, 1).numpy())
        return np.concatenate(out).astype(float)


def create(kind: str, threads: int = 0, epochs: int = 8, max_samples: int = 24_000):
    return TreeModel(kind, threads) if kind in TREE_MODELS else DeepModel(kind, threads, epochs=epochs, max_samples=max_samples)


class Calibrator:
    """Régression logistique sur les log-probabilités, ajustée sur une période que le modèle n'a pas vue.

    Fortement régularisée vers « ne rien changer aux fréquences observées » : un modèle sans information
    est ramené vers le taux de base au lieu de garder une fausse confiance.
    """

    def fit(self, p: np.ndarray, y: np.ndarray) -> Calibrator:
        self.model = LogisticRegression(C=0.5, max_iter=500).fit(self._logits(p), y.astype(int)) if len(np.unique(y)) == 3 else None
        self.prior = np.bincount(y.astype(int), minlength=3) / len(y)
        return self

    @staticmethod
    def _logits(p: np.ndarray) -> np.ndarray:
        z = np.log(np.clip(p, 1e-4, 1))
        return z - z.mean(axis=1, keepdims=True)

    def transform(self, p: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._logits(p)) if self.model is not None else np.tile(self.prior, (len(p), 1))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y.astype(int)], 1e-6, 1)).mean())


def brier(p: np.ndarray, hit: np.ndarray) -> float:
    return float(np.mean((p - hit) ** 2))


def reliability(p: np.ndarray, hit: np.ndarray, bins: int = 10) -> tuple[list[dict], float]:
    """Courbe de calibration par groupes de taille égale, et écart moyen entre annoncé et observé."""
    if len(p) < bins:
        return [], float("nan")
    table = [{"predicted": float(p[g].mean()), "observed": float(hit[g].mean()), "count": int(len(g))}
             for g in np.array_split(np.argsort(p, kind="stable"), bins)]
    return table, float(sum(abs(r["predicted"] - r["observed"]) * r["count"] for r in table) / len(p))
