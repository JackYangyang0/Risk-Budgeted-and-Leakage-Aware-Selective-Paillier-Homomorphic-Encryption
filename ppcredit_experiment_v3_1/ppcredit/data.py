from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MaxAbsScaler, OrdinalEncoder
from sklearn.metrics import roc_auc_score


@dataclass
class DatasetBundle:
    name: str
    feature_names: List[str]
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    model: LogisticRegression
    weights: np.ndarray
    intercept: float
    baseline_auc: float
    preprocessor: "StableTabularPreprocessor"


class StableTabularPreprocessor:
    """Keep one transformed dimension per original feature and preserve numeric zeros.

    Categorical columns are ordinal-encoded using mappings fitted on the training set.
    The whole matrix is then MaxAbs-scaled, which does not center numeric columns and
    therefore preserves exact zeros. This is useful for the Secure-Zero experiment.
    """

    def __init__(self):
        self.feature_names: List[str] = []
        self.categorical_cols: List[str] = []
        self.numeric_cols: List[str] = []
        self.encoders: Dict[str, OrdinalEncoder] = {}
        self.numeric_fill: Dict[str, float] = {}
        self.scaler = MaxAbsScaler()

    @staticmethod
    def _is_categorical(s: pd.Series) -> bool:
        return (
            pd.api.types.is_object_dtype(s)
            or pd.api.types.is_string_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
        )

    def fit(self, X: pd.DataFrame) -> "StableTabularPreprocessor":
        self.feature_names = [str(c) for c in X.columns]
        arr_cols = []
        for col in X.columns:
            s = X[col]
            if self._is_categorical(s):
                self.categorical_cols.append(str(col))
                enc = OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1,
                    encoded_missing_value=-1,
                )
                v = s.astype("string").fillna("__MISSING__").to_numpy().reshape(-1, 1)
                enc.fit(v)
                self.encoders[str(col)] = enc
                arr_cols.append(enc.transform(v).reshape(-1))
            else:
                self.numeric_cols.append(str(col))
                vals = pd.to_numeric(s, errors="coerce")
                med = float(vals.median()) if vals.notna().any() else 0.0
                self.numeric_fill[str(col)] = med
                arr_cols.append(vals.fillna(med).to_numpy(dtype=float))
        arr = np.column_stack(arr_cols).astype(float)
        self.scaler.fit(arr)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        arr_cols = []
        for col in self.feature_names:
            s = X[col]
            if col in self.encoders:
                v = s.astype("string").fillna("__MISSING__").to_numpy().reshape(-1, 1)
                arr_cols.append(self.encoders[col].transform(v).reshape(-1))
            else:
                vals = pd.to_numeric(s, errors="coerce").fillna(self.numeric_fill[col])
                arr_cols.append(vals.to_numpy(dtype=float))
        arr = np.column_stack(arr_cols).astype(float)
        return self.scaler.transform(arr)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)


def _normalize_target(dataset: str, y: pd.DataFrame | pd.Series) -> np.ndarray:
    yy = np.asarray(y).reshape(-1)
    if dataset == "german":
        # UCI Statlog German: 1 = Good, 2 = Bad. We use Bad as positive class.
        yy_num = pd.to_numeric(pd.Series(yy), errors="coerce").to_numpy()
        if np.isnan(yy_num).any():
            unique = sorted(pd.unique(pd.Series(yy).astype(str)))
            mapping = {u: i for i, u in enumerate(unique)}
            return np.asarray([mapping[str(v)] for v in yy], dtype=int)
        return (yy_num == 2).astype(int)
    yy_num = pd.to_numeric(pd.Series(yy), errors="coerce")
    if yy_num.notna().all():
        vals = yy_num.to_numpy(dtype=int)
        uniq = np.unique(vals)
        if set(uniq.tolist()) <= {0, 1}:
            return vals
        if len(uniq) == 2:
            return (vals == uniq.max()).astype(int)
    unique = sorted(pd.unique(pd.Series(yy).astype(str)))
    mapping = {u: i for i, u in enumerate(unique)}
    return np.asarray([mapping[str(v)] for v in yy], dtype=int)


def read_uci_csv(dataset: str, directory: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Read the two original UCI data.csv exports without network access."""
    if dataset in {"default", "creditcard", "default_credit"}:
        frame = pd.read_csv(directory / "default.csv")
        return frame.drop(columns=["ID", "Y"]), _normalize_target("default", frame["Y"])
    if dataset == "german":
        frame = pd.read_csv(directory / "german.csv")
        return frame.drop(columns="class"), _normalize_target("german", frame["class"])
    raise ValueError("dataset must be 'german' or 'default'")


def fetch_uci_dataset(dataset: str) -> tuple[pd.DataFrame, np.ndarray]:
    local = os.environ.get("PPCREDIT_DATA_DIR")
    if local:
        return read_uci_csv(dataset.lower(), Path(local))
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError(
            "ucimlrepo 未安装。请先运行: pip install -r requirements.txt"
        ) from exc

    dataset = dataset.lower()
    if dataset == "german":
        ds = fetch_ucirepo(id=144)
    elif dataset in {"default", "creditcard", "default_credit"}:
        ds = fetch_ucirepo(id=350)
        dataset = "default"
    else:
        raise ValueError("dataset must be 'german' or 'default'")

    X = ds.data.features.copy()
    X.columns = [str(c) for c in X.columns]
    y = _normalize_target(dataset, ds.data.targets)
    return X, y


def load_and_train(
    dataset: str,
    test_size: float = 0.30,
    seed: int = 42,
) -> DatasetBundle:
    dataset = dataset.lower()
    if dataset in {"creditcard", "default_credit"}:
        dataset = "default"
    X_raw, y = fetch_uci_dataset(dataset)
    return fit_split(dataset, X_raw, y, test_size=test_size, seed=seed)


def fit_split(dataset: str, X_raw: pd.DataFrame, y: np.ndarray,
              test_size: float = 0.30, seed: int = 42) -> DatasetBundle:
    """Fit the original preprocessing and scorer on a supplied UCI feature table."""
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=test_size, random_state=seed, stratify=y
    )

    pp = StableTabularPreprocessor().fit(X_train_raw)
    X_train = pp.transform(X_train_raw)
    X_test = pp.transform(X_test_raw)

    model = LogisticRegression(max_iter=3000, random_state=seed)
    model.fit(X_train, y_train)
    decision = model.decision_function(X_test)
    auc = float(roc_auc_score(y_test, decision))

    return DatasetBundle(
        name=dataset,
        feature_names=list(pp.feature_names),
        X_train=np.asarray(X_train, dtype=float),
        X_test=np.asarray(X_test, dtype=float),
        y_train=np.asarray(y_train, dtype=int),
        y_test=np.asarray(y_test, dtype=int),
        model=model,
        weights=np.asarray(model.coef_[0], dtype=float),
        intercept=float(model.intercept_[0]),
        baseline_auc=auc,
        preprocessor=pp,
    )
