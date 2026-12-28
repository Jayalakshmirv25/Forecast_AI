from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from backend.state import TrainedModelEntry, new_id, sanitize_for_json, store

warnings.filterwarnings("ignore")


def _get_torch():
    import torch
    import torch.nn as nn
    torch.set_num_threads(2)
    return torch, nn


def _get_xgb():
    from xgboost import XGBClassifier, XGBRegressor
    return XGBClassifier, XGBRegressor


def _set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch, _ = _get_torch()
    torch.manual_seed(seed)


def _build_tab_rnn_net(cell_type: str, input_dim: int, hidden_dim: int, output_dim: int):
    _, nn = _get_torch()

    class _TabRNNNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            rnn_cls = nn.LSTM if cell_type.upper() == "LSTM" else nn.GRU
            self.rnn = rnn_cls(input_size=1, hidden_size=hidden_dim, num_layers=1, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(hidden_dim + input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, output_dim),
            )

        def forward(self, x):
            seq = x.unsqueeze(-1)
            out, _ = self.rnn(seq)
            last_hidden = out[:, -1, :]
            combined = _get_torch()[0].cat([last_hidden, x], dim=1)
            return self.head(combined)

    return _TabRNNNet()


class TorchTabularRNNRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible PyTorch LSTM or GRU regressor."""

    def __init__(self, cell_type: str = "LSTM", hidden_dim: int = 32, epochs: int = 35, lr: float = 0.01) -> None:
        self.cell_type = cell_type
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchTabularRNNRegressor":
        torch, nn = _get_torch()
        _set_seeds(42)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.y_mean_ = float(np.mean(y_arr))
        self.y_std_ = float(np.std(y_arr)) or 1.0
        y_norm = (y_arr - self.y_mean_) / self.y_std_

        self.net_ = _build_tab_rnn_net(self.cell_type, X_arr.shape[1], self.hidden_dim, 1)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        ds = torch.utils.data.TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_norm))
        loader = torch.utils.data.DataLoader(ds, batch_size=min(64, max(8, len(X_arr))), shuffle=True)

        self.net_.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                pred = self.net_(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        torch, _ = _get_torch()
        self.net_.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
            preds = self.net_(X_t).numpy().reshape(-1)
        return preds * self.y_std_ + self.y_mean_


class TorchTabularRNNClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible PyTorch LSTM or GRU classifier."""

    def __init__(self, cell_type: str = "LSTM", hidden_dim: int = 32, epochs: int = 40, lr: float = 0.01) -> None:
        self.cell_type = cell_type
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchTabularRNNClassifier":
        torch, nn = _get_torch()
        _set_seeds(42)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_arr)
        n_classes = int(len(self.classes_))

        self.net_ = _build_tab_rnn_net(self.cell_type, X_arr.shape[1], self.hidden_dim, n_classes)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()

        ds = torch.utils.data.TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
        loader = torch.utils.data.DataLoader(ds, batch_size=min(64, max(8, len(X_arr))), shuffle=True)

        self.net_.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                logits = self.net_(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        torch, _ = _get_torch()
        self.net_.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
            logits = self.net_(X_t)
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]


def _build_seq_rnn_forecaster(cell_type: str, n_features: int, hidden_dim: int = 48, num_layers: int = 2):
    _, nn = _get_torch()

    class _SeqRNNForecaster(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            rnn_cls = nn.LSTM if cell_type.upper() == "LSTM" else nn.GRU
            self.rnn = rnn_cls(
                input_size=n_features,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.1 if num_layers > 1 else 0.0,
            )
            self.fc = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, n_features),
            )

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.fc(out[:, -1, :])

    return _SeqRNNForecaster()


def _fit_predict_seq_rnn(
    mat: np.ndarray,
    steps: int,
    cell_type: str,
    seq_len: int,
    epochs: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train a PyTorch LSTM or GRU on sliding time windows (N, K) and forecast `steps` ahead recursively."""
    torch, nn = _get_torch()
    _set_seeds(42)
    n, k = mat.shape
    seq_len = max(2, min(seq_len, max(2, n // 3)))

    means = np.mean(mat, axis=0)
    stds = np.std(mat, axis=0)
    stds = np.where(stds < 1e-8, 1.0, stds)
    scaled = (mat - means) / stds

    X_seq, y_seq = [], []
    for i in range(seq_len, n):
        X_seq.append(scaled[i - seq_len:i])
        y_seq.append(scaled[i])

    X_arr = np.array(X_seq, dtype=np.float32)
    y_arr = np.array(y_seq, dtype=np.float32)

    net = _build_seq_rnn_forecaster(cell_type=cell_type, n_features=k, hidden_dim=48, num_layers=2)
    opt = torch.optim.Adam(net.parameters(), lr=0.008, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
    loader = torch.utils.data.DataLoader(ds, batch_size=min(32, max(4, len(X_arr))), shuffle=True)

    net.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            pred = net(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        fitted_scaled = net(torch.from_numpy(X_arr)).numpy()
        resid_scaled = y_arr - fitted_scaled
        resid_std = np.std(resid_scaled * stds, axis=0)
        resid_std = np.maximum(resid_std, stds * 0.05)

        window = scaled[-seq_len:].copy()
        preds_scaled = []
        for _ in range(steps):
            inp = torch.from_numpy(window.astype(np.float32)).unsqueeze(0)
            yhat = net(inp).numpy()[0]
            preds_scaled.append(yhat)
            window = np.vstack([window[1:], yhat])

    fc_mid = np.array(preds_scaled, dtype=float) * stds + means
    return fc_mid, resid_std


class DateFeatureExpander(BaseEstimator, TransformerMixin):
    """Expand datetime columns into numeric calendar components before ColumnTransformer."""

    def __init__(self, datetime_cols: List[str]):
        self.datetime_cols = datetime_cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DateFeatureExpander":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in self.datetime_cols:
            if col in out.columns:
                dt = pd.to_datetime(out[col], errors="coerce", format="mixed")
                out[f"{col}__year"] = dt.dt.year
                out[f"{col}__month"] = dt.dt.month
                out[f"{col}__day"] = dt.dt.day
                out[f"{col}__dayofweek"] = dt.dt.dayofweek
                out = out.drop(columns=[col])
        return out


def _detect_task_type(series: pd.Series, requested: str) -> str:
    if requested in ("regression", "classification"):
        return requested
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        return "classification"
    nunique = series.nunique(dropna=True)
    if nunique <= 12 and pd.api.types.is_integer_dtype(series):
        return "classification"
    return "regression"


def train_tabular_ml(
    df: pd.DataFrame,
    dataset_id: str,
    target_col: str,
    feature_cols: Optional[List[str]] = None,
    task_type: str = "auto",
    model_type: str = "compare_all",
    test_size: float = 0.2,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """Train and benchmark XGBoost, Random Forest, LSTM, GRU, and baseline ML models on user-selected target."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    work = df.dropna(subset=[target_col]).copy()
    if len(work) < 20:
        raise ValueError("At least 20 non-null target rows are required to train a reliable ML model.")

    if not feature_cols:
        candidates = []
        for col in work.columns:
            if col == target_col:
                continue
            col_l = col.lower()
            if (col_l == "id" or col_l.endswith("_id")) and work[col].nunique() > 0.5 * len(work):
                continue
            candidates.append(col)
        feature_cols = candidates
    else:
        feature_cols = [c for c in feature_cols if c in work.columns and c != target_col]

    if not feature_cols:
        raise ValueError("No valid feature columns selected for training.")

    X = work[feature_cols].copy()
    y_raw = work[target_col].copy()

    resolved_task = _detect_task_type(y_raw, task_type)
    label_encoder: Optional[LabelEncoder] = None
    class_names: Optional[List[str]] = None

    if resolved_task == "classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]
        if len(class_names) < 2:
            raise ValueError("Classification requires at least 2 distinct target classes.")
    else:
        y = pd.to_numeric(y_raw, errors="coerce").values
        mask = ~np.isnan(y)
        X = X.loc[mask].reset_index(drop=True)
        y = y[mask]

    dt_cols = [c for c in feature_cols if pd.api.types.is_datetime64_any_dtype(X[c])]
    expander = DateFeatureExpander(dt_cols)
    X_expanded = expander.transform(X)

    num_cols = [c for c in X_expanded.columns if pd.api.types.is_numeric_dtype(X_expanded[c]) or pd.api.types.is_bool_dtype(X_expanded[c])]
    cat_cols = [c for c in X_expanded.columns if c not in num_cols]
    cat_cols_kept = [c for c in cat_cols if X_expanded[c].nunique(dropna=True) <= 40]
    for c in cat_cols:
        if c not in cat_cols_kept:
            freq_map = X_expanded[c].astype(str).value_counts(normalize=True).to_dict()
            X_expanded[f"{c}__freq"] = X_expanded[c].astype(str).map(freq_map).fillna(0.0)
            num_cols.append(f"{c}__freq")
            X_expanded = X_expanded.drop(columns=[c])
    cat_cols = cat_cols_kept

    for c in num_cols:
        if pd.api.types.is_bool_dtype(X_expanded[c]):
            X_expanded[c] = X_expanded[c].astype(float)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ],
        remainder="drop",
    )

    stratify = y if (resolved_task == "classification" and np.min(np.bincount(y)) >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_expanded, y, test_size=float(np.clip(test_size, 0.1, 0.4)), random_state=42, stratify=stratify
    )

    XGBClassifier, XGBRegressor = _get_xgb()
    if resolved_task == "regression":
        model_zoo = {
            "xgboost": ("XGBoost", XGBRegressor(n_estimators=180, max_depth=6, learning_rate=0.06, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1, verbosity=0)),
            "random_forest": ("Random Forest", RandomForestRegressor(n_estimators=160, max_depth=14, random_state=42, n_jobs=-1)),
            "lstm": ("LSTM (PyTorch)", TorchTabularRNNRegressor(cell_type="LSTM", hidden_dim=32, epochs=35)),
            "gru": ("GRU (PyTorch)", TorchTabularRNNRegressor(cell_type="GRU", hidden_dim=32, epochs=35)),
            "gradient_boosting": ("Hist Gradient Boosting", HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06, random_state=42)),
            "extra_trees": ("Extra Trees", ExtraTreesRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)),
            "linear": ("Ridge Regression", Ridge(alpha=1.0)),
        }
    else:
        n_cls = len(class_names or [])
        xgb_obj = "binary:logistic" if n_cls == 2 else "multi:softprob"
        model_zoo = {
            "xgboost": ("XGBoost", XGBClassifier(n_estimators=180, max_depth=6, learning_rate=0.06, objective=xgb_obj, eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0)),
            "random_forest": ("Random Forest", RandomForestClassifier(n_estimators=160, max_depth=14, random_state=42, n_jobs=-1)),
            "lstm": ("LSTM (PyTorch)", TorchTabularRNNClassifier(cell_type="LSTM", hidden_dim=32, epochs=50)),
            "gru": ("GRU (PyTorch)", TorchTabularRNNClassifier(cell_type="GRU", hidden_dim=32, epochs=50)),
            "gradient_boosting": ("Hist Gradient Boosting", HistGradientBoostingClassifier(max_iter=180, learning_rate=0.06, random_state=42)),
            "extra_trees": ("Extra Trees", ExtraTreesClassifier(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)),
            "linear": ("Logistic Regression", LogisticRegression(max_iter=1000)),
        }

    if model_type == "compare_all":
        keys_to_run = ["xgboost", "random_forest", "lstm", "gru", "gradient_boosting", "linear"]
    else:
        keys_to_run = [model_type] if model_type in model_zoo else ["xgboost"]

    leaderboard: List[Dict[str, Any]] = []
    best_pipe = None
    best_score = -1e18
    best_name = ""
    best_preds = None
    best_metrics: Dict[str, Any] = {}

    cv = max(2, min(int(cv_folds), 10, len(X_train) // 5 if len(X_train) >= 15 else 2))

    for key in keys_to_run:
        display_name, estimator = model_zoo[key]
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        if resolved_task == "regression":
            r2 = float(r2_score(y_test, preds))
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae = float(mean_absolute_error(y_test, preds))
            nonzero = np.abs(y_test) > 1e-6
            mape = float(mean_absolute_percentage_error(y_test[nonzero], preds[nonzero]) * 100.0) if np.any(nonzero) else None
            if key in ("lstm", "gru"):
                cv_sc = r2  # keep fast for neural models
            else:
                try:
                    cv_sc = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")))
                except Exception:
                    cv_sc = r2
            m = {"primary_metric": r2, "r2": round(r2, 4), "rmse": round(rmse, 4), "mae": round(mae, 4), "mape": round(mape, 2) if mape is not None else None, "cv_score": round(cv_sc, 4)}
            score_cmp = r2
        else:
            acc = float(accuracy_score(y_test, preds))
            f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
            prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
            rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
            roc_auc = None
            if hasattr(pipe, "predict_proba"):
                try:
                    probs = pipe.predict_proba(X_test)
                    if len(class_names or []) == 2:
                        roc_auc = float(roc_auc_score(y_test, probs[:, 1]))
                    else:
                        roc_auc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="weighted"))
                except Exception:
                    roc_auc = None
            if key in ("lstm", "gru"):
                cv_sc = f1
            else:
                try:
                    cv_sc = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_weighted")))
                except Exception:
                    cv_sc = f1
            m = {
                "primary_metric": f1,
                "accuracy": round(acc, 4),
                "f1_weighted": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
                "cv_score": round(cv_sc, 4),
            }
            score_cmp = f1

        leaderboard.append({"key": key, "model": display_name, **m})
        if score_cmp > best_score:
            best_score = score_cmp
            best_pipe = pipe
            best_name = display_name
            best_preds = preds
            best_metrics = m

    leaderboard.sort(key=lambda r: r["primary_metric"], reverse=True)

    # Feature importances (tree importances, linear coefs, or permutation importance for LSTM/GRU)
    feature_importances = []
    try:
        prep_fitted = best_pipe.named_steps["prep"]
        feat_names = prep_fitted.get_feature_names_out()
        model_step = best_pipe.named_steps["model"]
        if hasattr(model_step, "feature_importances_"):
            raw_imp = model_step.feature_importances_
            agg_imp: Dict[str, float] = {}
            for fname, imp_val in zip(feat_names, raw_imp):
                clean = fname.split("__", 1)[-1]
                matched_orig = next((orig for orig in X_expanded.columns if clean == orig or clean.startswith(orig + "_")), clean)
                matched_orig = matched_orig.split("__")[0]
                agg_imp[matched_orig] = agg_imp.get(matched_orig, 0.0) + float(imp_val)
        elif hasattr(model_step, "coef_"):
            coef = np.abs(model_step.coef_)
            raw_imp = np.mean(coef, axis=0) if coef.ndim > 1 else coef
            agg_imp = {}
            for fname, imp_val in zip(feat_names, raw_imp):
                clean = fname.split("__", 1)[-1]
                matched_orig = next((orig for orig in X_expanded.columns if clean == orig or clean.startswith(orig + "_")), clean)
                matched_orig = matched_orig.split("__")[0]
                agg_imp[matched_orig] = agg_imp.get(matched_orig, 0.0) + float(imp_val)
        else:
            perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=5, random_state=42)
            agg_imp = {}
            for col, val in zip(X_expanded.columns, np.maximum(perm.importances_mean, 0.0)):
                orig = col.split("__")[0]
                agg_imp[orig] = agg_imp.get(orig, 0.0) + float(val)

        total_imp = sum(agg_imp.values()) or 1.0
        for k, v in sorted(agg_imp.items(), key=lambda kv: kv[1], reverse=True)[:15]:
            feature_importances.append({"feature": k, "importance_pct": round(v / total_imp * 100.0, 2)})
    except Exception:
        pass

    diagnostics: Dict[str, Any] = {}
    if resolved_task == "regression":
        sample_idx = np.arange(len(y_test))
        if len(sample_idx) > 400:
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(sample_idx, size=400, replace=False)
        diagnostics = {
            "actual": y_test[sample_idx].tolist(),
            "predicted": best_preds[sample_idx].tolist(),
            "residuals": (y_test[sample_idx] - best_preds[sample_idx]).tolist(),
        }
    else:
        cm = confusion_matrix(y_test, best_preds)
        diagnostics = {"confusion_matrix": cm.tolist(), "class_names": class_names}

    input_schema = []
    for col in feature_cols:
        if pd.api.types.is_datetime64_any_dtype(work[col]):
            valid_dt = work[col].dropna()
            default_val = valid_dt.median().strftime("%Y-%m-%d") if len(valid_dt) else pd.Timestamp.utcnow().strftime("%Y-%m-%d")
            input_schema.append({"name": col, "type": "date", "default": default_val})
        elif pd.api.types.is_numeric_dtype(work[col]):
            valid_n = pd.to_numeric(work[col], errors="coerce").dropna()
            input_schema.append({
                "name": col,
                "type": "number",
                "default": round(float(valid_n.median()), 3) if len(valid_n) else 0.0,
                "min": round(float(valid_n.min()), 3) if len(valid_n) else 0.0,
                "max": round(float(valid_n.max()), 3) if len(valid_n) else 100.0,
            })
        else:
            opts = work[col].dropna().astype(str).value_counts().head(25).index.tolist()
            input_schema.append({"name": col, "type": "select", "options": opts, "default": opts[0] if opts else ""})

    model_id = new_id("mdl")
    model_bundle = {
        "expander": expander,
        "pipeline": best_pipe,
        "label_encoder": label_encoder,
        "class_names": class_names,
        "expanded_columns": list(X_expanded.columns),
        "raw_df_cols": feature_cols,
        "freq_maps": {
            c: work[c].astype(str).value_counts(normalize=True).to_dict()
            for c in feature_cols
            if c not in dt_cols and not pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c]) and work[c].nunique(dropna=True) > 40
        },
    }
    store.add_model(
        TrainedModelEntry(
            model_id=model_id,
            dataset_id=dataset_id,
            task_type=resolved_task,
            model_name=best_name,
            target_col=target_col,
            feature_cols=feature_cols,
            pipeline=model_bundle,
            feature_metadata={"input_schema": input_schema},
            metrics=best_metrics,
        )
    )

    return sanitize_for_json({
        "model_id": model_id,
        "task_type": resolved_task,
        "target_col": target_col,
        "best_model": best_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_metrics": best_metrics,
        "leaderboard": leaderboard,
        "feature_importances": feature_importances,
        "diagnostics": diagnostics,
        "input_schema": input_schema,
    })


def predict_single_row(model_id: str, features: Dict[str, Any]) -> Dict[str, Any]:
    """Run live inference on a single user-edited row using a trained model from the store."""
    entry = store.get_model(model_id)
    bundle = entry.pipeline
    row_df = pd.DataFrame([{col: features.get(col) for col in entry.feature_cols}])
    X_exp = bundle["expander"].transform(row_df)

    for col, fmap in bundle.get("freq_maps", {}).items():
        if col in X_exp.columns:
            X_exp[f"{col}__freq"] = X_exp[col].astype(str).map(fmap).fillna(0.0)
            X_exp = X_exp.drop(columns=[col])

    for c in bundle["expanded_columns"]:
        if c not in X_exp.columns:
            X_exp[c] = np.nan
    X_exp = X_exp[bundle["expanded_columns"]]

    pipe = bundle["pipeline"]
    pred_raw = pipe.predict(X_exp)[0]
    result: Dict[str, Any] = {
        "model_id": model_id,
        "model_name": entry.model_name,
        "target_col": entry.target_col,
        "task_type": entry.task_type,
    }

    if entry.task_type == "classification" and bundle["label_encoder"] is not None:
        pred_label = bundle["label_encoder"].inverse_transform([int(pred_raw)])[0]
        result["prediction"] = str(pred_label)
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(X_exp)[0]
            result["probabilities"] = [
                {"class": cname, "probability": round(float(p) * 100.0, 2)}
                for cname, p in zip(bundle["class_names"], probs)
            ]
    else:
        result["prediction"] = round(float(pred_raw), 4)

    return sanitize_for_json(result)


def _prepare_time_series_frame(
    df: pd.DataFrame,
    date_col: str,
    target_cols: List[str],
    freq: str = "auto",
    agg: str = "sum",
) -> Tuple[pd.DataFrame, str]:
    """Resample and align one or more time-series variables onto a regular datetime index."""
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found.")
    for t in target_cols:
        if t not in df.columns:
            raise ValueError(f"Target column '{t}' not found.")

    work = df[[date_col] + target_cols].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce", format="mixed")
    for t in target_cols:
        work[t] = pd.to_numeric(work[t], errors="coerce")
    work = work.dropna(subset=[date_col]).sort_values(date_col)
    if len(work) < 6:
        raise ValueError("At least 6 valid timestamped records are required for time-series forecasting.")

    agg_fn = agg if agg in ("sum", "mean", "median", "max", "min") else "sum"

    resolved_freq = freq.upper() if freq and freq != "auto" else ""
    if not resolved_freq:
        span_days = max(1, (work[date_col].max() - work[date_col].min()).days)
        if span_days > 400 and len(work[date_col].dt.to_period("M").unique()) >= 10:
            resolved_freq = "MS"
        else:
            resolved_freq = "D"
    freq_map = {"D": "D", "W": "W-MON", "M": "MS", "MS": "MS", "H": "h"}
    pd_freq = freq_map.get(resolved_freq, "D")

    ts_df = work.set_index(date_col)[target_cols].resample(pd_freq).agg(agg_fn)
    ts_df = ts_df.interpolate(method="linear").ffill().bfill()

    if len(ts_df) < 10 and pd_freq != "D":
        pd_freq = "D"
        ts_df = work.set_index(date_col)[target_cols].resample("D").agg(agg_fn).interpolate().ffill().bfill()

    return ts_df, pd_freq


def _build_lag_features(series: np.ndarray, dates: pd.DatetimeIndex, lags: int) -> np.ndarray:
    n = len(series)
    rows = []
    for i in range(lags, n):
        lag_feats = [series[i - k] for k in range(1, lags + 1)]
        win = series[max(0, i - lags):i]
        roll_mean = float(np.mean(win))
        roll_std = float(np.std(win)) if len(win) > 1 else 0.0
        dt = dates[i]
        cal = [
            float(i),
            np.sin(2 * np.pi * dt.dayofweek / 7.0),
            np.cos(2 * np.pi * dt.dayofweek / 7.0),
            np.sin(2 * np.pi * dt.month / 12.0),
            np.cos(2 * np.pi * dt.month / 12.0),
        ]
        rows.append(lag_feats + [roll_mean, roll_std] + cal)
    return np.array(rows, dtype=float)


def _forecast_single_series_tree(
    values: np.ndarray,
    dates: pd.DatetimeIndex,
    horizon: int,
    pd_freq: str,
    algo: str = "xgboost",
) -> Tuple[np.ndarray, float]:
    n = len(values)
    lags = max(2, min(14, n // 3))
    X = _build_lag_features(values, dates, lags)
    y = values[lags:]
    if algo == "random_forest":
        model = RandomForestRegressor(n_estimators=140, max_depth=10, random_state=42, n_jobs=-1)
    else:
        _, XGBRegressor = _get_xgb()
        model = XGBRegressor(n_estimators=160, max_depth=5, learning_rate=0.06, random_state=42, n_jobs=-1, verbosity=0)

    model.fit(X, y)
    resid_std = float(np.std(y - model.predict(X))) if len(y) > 2 else float(np.std(values) * 0.1)

    history = list(values.astype(float))
    future_dates = pd.date_range(start=dates[-1], periods=horizon + 1, freq=pd_freq)[1:]
    preds = []
    for step, dt in enumerate(future_dates):
        i = n + step
        lag_feats = [history[-k] for k in range(1, lags + 1)]
        win = history[-lags:]
        roll_mean = float(np.mean(win))
        roll_std = float(np.std(win)) if len(win) > 1 else 0.0
        cal = [
            float(i),
            np.sin(2 * np.pi * dt.dayofweek / 7.0),
            np.cos(2 * np.pi * dt.dayofweek / 7.0),
            np.sin(2 * np.pi * dt.month / 12.0),
            np.cos(2 * np.pi * dt.month / 12.0),
        ]
        x_row = np.array(lag_feats + [roll_mean, roll_std] + cal, dtype=float).reshape(1, -1)
        yhat = float(model.predict(x_row)[0])
        preds.append(yhat)
        history.append(yhat)

    return np.array(preds, dtype=float), resid_std


def forecast_univariate(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    horizon: int = 14,
    freq: str = "auto",
    model_type: str = "ensemble",
    agg: str = "sum",
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Forecast a single time-series variable using LSTM, GRU, XGBoost, Random Forest, Ensemble, Holt-Winters, or SARIMAX."""
    ts_df, pd_freq = _prepare_time_series_frame(df, date_col, [target_col], freq=freq, agg=agg)
    series = ts_df[target_col]
    n = len(series)
    if n < 8:
        raise ValueError("Need at least 8 resampled time periods for univariate forecasting.")

    h = max(1, min(int(horizon), 180))
    holdout = max(2, min(h, n // 4))
    train_s = series.iloc[:-holdout]
    test_s = series.iloc[-holdout:]

    z_mult = 1.96 if confidence >= 0.95 else (1.645 if confidence >= 0.90 else 1.28)
    seasonal_periods = 7 if pd_freq == "D" else (12 if pd_freq == "MS" else (4 if pd_freq.startswith("W") else 24))

    def run_model(s_in: pd.Series, steps: int, kind: str) -> Tuple[np.ndarray, float]:
        vals = s_in.values.astype(float)
        if kind == "lstm":
            fc, rstd = _fit_predict_seq_rnn(vals.reshape(-1, 1), steps, cell_type="LSTM", seq_len=max(3, min(14, len(vals) // 3)))
            return fc.reshape(-1), float(rstd[0])
        if kind == "gru":
            fc, rstd = _fit_predict_seq_rnn(vals.reshape(-1, 1), steps, cell_type="GRU", seq_len=max(3, min(14, len(vals) // 3)))
            return fc.reshape(-1), float(rstd[0])
        if kind == "xgboost":
            return _forecast_single_series_tree(vals, s_in.index, steps, pd_freq, algo="xgboost")
        if kind == "random_forest":
            return _forecast_single_series_tree(vals, s_in.index, steps, pd_freq, algo="random_forest")
        if kind == "holt_winters":
            try:
                from statsmodels.tsa.holtwinters import ExponentialSmoothing
                use_seasonal = len(vals) >= seasonal_periods * 2
                fit = ExponentialSmoothing(
                    vals,
                    trend="add",
                    seasonal="add" if use_seasonal else None,
                    seasonal_periods=seasonal_periods if use_seasonal else None,
                ).fit(optimized=True)
                return np.asarray(fit.forecast(steps), dtype=float), float(np.std(fit.resid))
            except Exception:
                return _forecast_single_series_tree(vals, s_in.index, steps, pd_freq, algo="xgboost")
        if kind == "sarimax":
            try:
                from statsmodels.tsa.statespace.sarimax import SARIMAX
                order = (1, 1, 1) if len(vals) > 15 else (1, 0, 0)
                fit = SARIMAX(vals, order=order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                return np.asarray(fit.forecast(steps=steps), dtype=float), float(np.std(fit.resid))
            except Exception:
                return _forecast_single_series_tree(vals, s_in.index, steps, pd_freq, algo="xgboost")
        if kind == "ensemble":
            p_lstm, s1 = run_model(s_in, steps, "lstm")
            p_gru, s2 = run_model(s_in, steps, "gru")
            p_xgb, s3 = run_model(s_in, steps, "xgboost")
            p_rf, s4 = run_model(s_in, steps, "random_forest")
            return (p_lstm + p_gru + p_xgb + p_rf) / 4.0, float(np.mean([s1, s2, s3, s4]))

        return _forecast_single_series_tree(vals, s_in.index, steps, pd_freq, algo="xgboost")

    allowed = ("lstm", "gru", "xgboost", "random_forest", "ensemble", "holt_winters", "sarimax")
    chosen = model_type if model_type in allowed else "ensemble"

    bt_preds, _ = run_model(train_s, holdout, chosen)
    y_true = test_s.values.astype(float)
    rmse = float(np.sqrt(mean_squared_error(y_true, bt_preds)))
    mae = float(mean_absolute_error(y_true, bt_preds))
    nz = np.abs(y_true) > 1e-6
    mape = float(mean_absolute_percentage_error(y_true[nz], bt_preds[nz]) * 100.0) if np.any(nz) else None

    fc_vals, resid_std = run_model(series, h, chosen)
    err_scale = max(resid_std, rmse * 0.8, float(np.std(series.values) * 0.05))
    step_growth = np.sqrt(np.arange(1, h + 1))
    lower = fc_vals - z_mult * err_scale * step_growth
    upper = fc_vals + z_mult * err_scale * step_growth

    future_dates = pd.date_range(start=series.index[-1], periods=h + 1, freq=pd_freq)[1:]

    return sanitize_for_json({
        "target_col": target_col,
        "freq": pd_freq,
        "model": chosen,
        "horizon": h,
        "history": {"dates": [d.isoformat() for d in series.index], "values": series.values.tolist()},
        "backtest": {
            "dates": [d.isoformat() for d in test_s.index],
            "actual": y_true.tolist(),
            "predicted": bt_preds.tolist(),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 2) if mape is not None else None,
        },
        "forecast": {
            "dates": [d.isoformat() for d in future_dates],
            "values": fc_vals.tolist(),
            "lower": lower.tolist(),
            "upper": upper.tolist(),
        },
        "insights": [
            f"Forecasted '{target_col}' for {h} periods ({pd_freq}) using '{chosen.upper()}'.",
            f"Holdout backtest ({holdout} periods): RMSE = {rmse:,.2f}, MAE = {mae:,.2f}" + (f", MAPE = {mape:.1f}%." if mape is not None else "."),
            f"Projected end-of-horizon value: {fc_vals[-1]:,.2f} (95% CI: [{lower[-1]:,.2f}, {upper[-1]:,.2f}]).",
        ],
    })


def forecast_multivariate(
    df: pd.DataFrame,
    date_col: str,
    target_cols: List[str],
    horizon: int = 14,
    freq: str = "auto",
    model_type: str = "lstm",
    agg: str = "sum",
    lags: int = 5,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """
    Jointly forecast MULTIPLE time-series variables together using:
      - Multivariate PyTorch LSTM ('lstm')
      - Multivariate PyTorch GRU ('gru')
      - Multi-Output XGBoost ('multi_output_xgboost')
      - Multi-Output Random Forest ('multi_output_rf')
      - Vector Autoregression ('var')
      - Ensemble ('ensemble': averages LSTM + GRU + XGBoost + Random Forest)
    """
    unique_targets = list(dict.fromkeys(target_cols))
    if len(unique_targets) < 2:
        raise ValueError("Multivariate forecasting requires selecting at least 2 numeric variables together.")

    ts_df, pd_freq = _prepare_time_series_frame(df, date_col, unique_targets, freq=freq, agg=agg)
    n = len(ts_df)
    k_vars = len(unique_targets)
    if n < 12:
        raise ValueError("Need at least 12 resampled time periods for multivariate forecasting.")

    h = max(1, min(int(horizon), 120))
    holdout = max(2, min(h, n // 5))
    max_safe_lags = max(1, min(int(lags), (n - holdout - 3) // (k_vars + 1), 12))

    z_mult = 1.96 if confidence >= 0.95 else (1.645 if confidence >= 0.90 else 1.28)
    alpha = 1.0 - confidence

    def _fit_predict_var(data_df: pd.DataFrame, steps: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        from statsmodels.tsa.vector_ar.var_model import VAR
        work_df = data_df.copy()
        for c in work_df.columns:
            if work_df[c].std() < 1e-9:
                work_df[c] = work_df[c] + np.random.default_rng(42).normal(0, 1e-5, size=len(work_df))
        model = VAR(work_df)
        p_lag = max(1, min(max_safe_lags, (len(work_df) - 2) // (k_vars + 1)))
        res = model.fit(maxlags=p_lag, ic="aic") if p_lag >= 2 else model.fit(1)
        if res.k_ar == 0:
            res = model.fit(1)
        fc_mid, fc_low, fc_high = res.forecast_interval(work_df.values[-res.k_ar:], steps=steps, alpha=alpha)
        return fc_mid, fc_low, fc_high

    def _build_joint_lag_matrix(mat: np.ndarray, dates: pd.DatetimeIndex, n_lags: int) -> Tuple[np.ndarray, np.ndarray]:
        X_rows, y_rows = [], []
        for i in range(n_lags, len(mat)):
            feats = []
            for lag in range(1, n_lags + 1):
                feats.extend(mat[i - lag].tolist())
            win_means = np.mean(mat[i - n_lags:i], axis=0).tolist()
            dt = dates[i]
            cal = [
                float(i),
                np.sin(2 * np.pi * dt.dayofweek / 7.0),
                np.cos(2 * np.pi * dt.dayofweek / 7.0),
                np.sin(2 * np.pi * dt.month / 12.0),
                np.cos(2 * np.pi * dt.month / 12.0),
            ]
            X_rows.append(feats + win_means + cal)
            y_rows.append(mat[i].tolist())
        return np.array(X_rows, dtype=float), np.array(y_rows, dtype=float)

    def _fit_predict_multi_ml(data_df: pd.DataFrame, steps: int, algo: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mat = data_df.values.astype(float)
        n_lags = max(2, min(int(lags), len(mat) // 3))
        X, Y = _build_joint_lag_matrix(mat, data_df.index, n_lags)

        if algo == "multi_output_rf":
            base = RandomForestRegressor(n_estimators=130, max_depth=10, random_state=42, n_jobs=-1)
        elif algo == "multi_output_ridge":
            base = Ridge(alpha=1.0)
        elif algo == "multi_output_gbm":
            base = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, random_state=42)
        else:
            _, XGBRegressor = _get_xgb()
            base = XGBRegressor(n_estimators=160, max_depth=5, learning_rate=0.06, random_state=42, n_jobs=-1, verbosity=0)

        sc = StandardScaler()
        X_sc = sc.fit_transform(X)
        reg = MultiOutputRegressor(base)
        reg.fit(X_sc, Y)
        resid_std = np.std(Y - reg.predict(X_sc), axis=0)
        resid_std = np.maximum(resid_std, np.std(mat, axis=0) * 0.05)

        history = [row.copy() for row in mat]
        future_dates = pd.date_range(start=data_df.index[-1], periods=steps + 1, freq=pd_freq)[1:]
        preds = []
        base_idx = len(mat)
        for step, dt in enumerate(future_dates):
            i = base_idx + step
            feats = []
            for lag in range(1, n_lags + 1):
                feats.extend(history[-lag].tolist())
            win_means = np.mean(np.array(history[-n_lags:]), axis=0).tolist()
            cal = [
                float(i),
                np.sin(2 * np.pi * dt.dayofweek / 7.0),
                np.cos(2 * np.pi * dt.dayofweek / 7.0),
                np.sin(2 * np.pi * dt.month / 12.0),
                np.cos(2 * np.pi * dt.month / 12.0),
            ]
            x_row = sc.transform(np.array(feats + win_means + cal, dtype=float).reshape(1, -1))
            yhat = reg.predict(x_row)[0]
            preds.append(yhat)
            history.append(yhat)

        fc_mid = np.array(preds, dtype=float)
        step_growth = np.sqrt(np.arange(1, steps + 1))[:, None]
        fc_low = fc_mid - z_mult * resid_std[None, :] * step_growth
        fc_high = fc_mid + z_mult * resid_std[None, :] * step_growth
        return fc_mid, fc_low, fc_high

    def _fit_predict_multi_rnn(data_df: pd.DataFrame, steps: int, cell_type: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mat = data_df.values.astype(float)
        fc_mid, resid_std = _fit_predict_seq_rnn(mat, steps=steps, cell_type=cell_type, seq_len=max(2, min(int(lags), len(mat) // 3)), epochs=60)
        step_growth = np.sqrt(np.arange(1, steps + 1))[:, None]
        fc_low = fc_mid - z_mult * resid_std[None, :] * step_growth
        fc_high = fc_mid + z_mult * resid_std[None, :] * step_growth
        return fc_mid, fc_low, fc_high

    allowed_mv = ("lstm", "gru", "multi_output_xgboost", "multi_output_rf", "ensemble", "var", "multi_output_gbm", "multi_output_ridge")
    chosen_model = model_type if model_type in allowed_mv else "lstm"

    def run_mv(data_df: pd.DataFrame, steps: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if chosen_model == "lstm":
            return _fit_predict_multi_rnn(data_df, steps, "LSTM")
        if chosen_model == "gru":
            return _fit_predict_multi_rnn(data_df, steps, "GRU")
        if chosen_model == "var":
            try:
                return _fit_predict_var(data_df, steps)
            except Exception:
                return _fit_predict_multi_ml(data_df, steps, "multi_output_xgboost")
        if chosen_model == "ensemble":
            m1, l1, h1 = _fit_predict_multi_rnn(data_df, steps, "LSTM")
            m2, l2, h2 = _fit_predict_multi_rnn(data_df, steps, "GRU")
            m3, l3, h3 = _fit_predict_multi_ml(data_df, steps, "multi_output_xgboost")
            m4, l4, h4 = _fit_predict_multi_ml(data_df, steps, "multi_output_rf")
            return (m1 + m2 + m3 + m4) / 4.0, (l1 + l2 + l3 + l4) / 4.0, (h1 + h2 + h3 + h4) / 4.0
        return _fit_predict_multi_ml(data_df, steps, chosen_model)

    train_df = ts_df.iloc[:-holdout]
    test_df = ts_df.iloc[-holdout:]
    bt_mid, _, _ = run_mv(train_df, holdout)

    per_var_metrics = []
    for idx, col in enumerate(unique_targets):
        yt = test_df[col].values.astype(float)
        yp = bt_mid[:, idx]
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        mae = float(mean_absolute_error(yt, yp))
        nz = np.abs(yt) > 1e-6
        mape = float(mean_absolute_percentage_error(yt[nz], yp[nz]) * 100.0) if np.any(nz) else None
        per_var_metrics.append({
            "variable": col,
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 2) if mape is not None else None,
        })

    fc_mid, fc_low, fc_high = run_mv(ts_df, h)
    future_dates = pd.date_range(start=ts_df.index[-1], periods=h + 1, freq=pd_freq)[1:]

    granger_matrix: List[List[Optional[float]]] = []
    significant_links: List[Dict[str, Any]] = []
    test_lag = max(1, min(3, n // 8))
    for i, target_v in enumerate(unique_targets):
        row_p: List[Optional[float]] = []
        for j, cause_v in enumerate(unique_targets):
            if i == j:
                row_p.append(None)
                continue
            try:
                from statsmodels.tsa.stattools import grangercausalitytests
                pair_df = ts_df[[target_v, cause_v]].dropna()
                gc_res = grangercausalitytests(pair_df, maxlag=[test_lag], verbose=False)
                p_val = float(gc_res[test_lag][0]["ssr_ftest"][1])
                row_p.append(round(p_val, 4))
                if p_val < 0.05:
                    significant_links.append({"cause": cause_v, "effect": target_v, "p_value": round(p_val, 4)})
            except Exception:
                row_p.append(None)
        granger_matrix.append(row_p)

    series_results = {}
    for idx, col in enumerate(unique_targets):
        series_results[col] = {
            "history_values": ts_df[col].values.tolist(),
            "backtest_predicted": bt_mid[:, idx].tolist(),
            "forecast_values": fc_mid[:, idx].tolist(),
            "forecast_lower": fc_low[:, idx].tolist(),
            "forecast_upper": fc_high[:, idx].tolist(),
        }

    forecast_table = []
    for step_i, dt in enumerate(future_dates):
        row_obj: Dict[str, Any] = {"date": dt.isoformat()}
        for idx, col in enumerate(unique_targets):
            row_obj[col] = round(float(fc_mid[step_i, idx]), 3)
            row_obj[f"{col}_lower"] = round(float(fc_low[step_i, idx]), 3)
            row_obj[f"{col}_upper"] = round(float(fc_high[step_i, idx]), 3)
        forecast_table.append(row_obj)

    insights = [
        f"Jointly forecasted {k_vars} time-series variables ({', '.join(unique_targets)}) for {h} periods ({pd_freq}) using '{chosen_model.upper()}'.",
    ]
    if significant_links:
        top_link = sorted(significant_links, key=lambda x: x["p_value"])[0]
        insights.append(f"Granger causality detected: '{top_link['cause']}' significantly leads '{top_link['effect']}' (p = {top_link['p_value']}).")
    else:
        insights.append("No strong pairwise Granger causality detected at p < 0.05 across the selected lag order.")

    return sanitize_for_json({
        "model": chosen_model,
        "freq": pd_freq,
        "horizon": h,
        "variables": unique_targets,
        "history_dates": [d.isoformat() for d in ts_df.index],
        "backtest_dates": [d.isoformat() for d in test_df.index],
        "forecast_dates": [d.isoformat() for d in future_dates],
        "series": series_results,
        "metrics": per_var_metrics,
        "granger_causality": {
            "variables": unique_targets,
            "p_value_matrix": granger_matrix,
            "significant_links": significant_links,
        },
        "forecast_table": forecast_table,
        "insights": insights,
    })
