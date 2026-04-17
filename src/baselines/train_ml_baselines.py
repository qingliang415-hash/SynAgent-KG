from __future__ import annotations

import argparse
import itertools
import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

try:
    import xgboost as xgb
except ImportError:
    xgb = None


LOGGER = logging.getLogger(__name__)


HIGHER_IS_BETTER = {"pcc", "auc"}
LOWER_IS_BETTER = {"rmse", "mse", "mae"}


@dataclass(frozen=True)
class TrainArgs:
    train_file: Path
    test_file: Path
    output_dir: Path
    model: str
    split_type: str
    inner_val_ratio: float
    selection_metric: str
    n_jobs: int
    seed: int
    drug_feature_path: Path
    cell_feature_path: Path


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def parse_args() -> TrainArgs:
    parser = argparse.ArgumentParser(description="Train traditional ML baselines with inner/outer split discipline")

    parser.add_argument("--train_file", required=True, help="outer-train csv")
    parser.add_argument("--test_file", required=True, help="outer-test csv")
    parser.add_argument("--output_dir", required=True)

    parser.add_argument(
        "--model",
        default="rf",
        choices=["rf", "xgboost", "svm", "all"],
        help="选择训练的基线模型",
    )
    parser.add_argument(
        "--split_type",
        default="cold_start",
        choices=["cold_start", "random"],
        help="inner split 模式",
    )
    parser.add_argument("--inner_val_ratio", type=float, default=0.1)
    parser.add_argument(
        "--selection_metric",
        default="pcc",
        choices=["pcc", "rmse", "auc"],
        help="inner val 选模指标",
    )

    parser.add_argument("--n_jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--drug_feature_path",
        default="data/processed/drug_ecfp_fingerprints.pkl",
    )
    parser.add_argument(
        "--cell_feature_path",
        default="data/processed/cell_line_features.pkl",
    )

    ns = parser.parse_args()
    return TrainArgs(
        train_file=Path(ns.train_file),
        test_file=Path(ns.test_file),
        output_dir=Path(ns.output_dir),
        model=str(ns.model),
        split_type=str(ns.split_type),
        inner_val_ratio=float(ns.inner_val_ratio),
        selection_metric=str(ns.selection_metric),
        n_jobs=int(ns.n_jobs),
        seed=int(ns.seed),
        drug_feature_path=Path(ns.drug_feature_path),
        cell_feature_path=Path(ns.cell_feature_path),
    )


def norm_drug(x: Any) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().lower()


def norm_cell(x: Any) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _infer_dim(feat_dict: Mapping[str, Any]) -> int:
    sample = next(iter(feat_dict.values()))
    arr = np.asarray(sample, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D feature, got shape={arr.shape}")
    return int(arr.shape[0])


def load_feature_assets(
    drug_feature_path: Path,
    cell_feature_path: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    raw_drug = load_pickle(drug_feature_path)
    raw_cell = load_pickle(cell_feature_path)

    if not isinstance(raw_drug, dict):
        raise ValueError(f"{drug_feature_path} is not a dict")
    if not isinstance(raw_cell, dict):
        raise ValueError(f"{cell_feature_path} is not a dict")

    drug_features: Dict[str, np.ndarray] = {}
    for k, v in raw_drug.items():
        nk = norm_drug(k)
        if not nk:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.ndim == 1:
            drug_features[nk] = arr

    cell_features: Dict[str, np.ndarray] = {}
    for k, v in raw_cell.items():
        if isinstance(k, str) and k.startswith("__"):
            continue
        nk = norm_cell(k)
        if not nk:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.ndim == 1:
            cell_features[nk] = arr

    if not drug_features:
        raise RuntimeError("drug_features is empty")
    if not cell_features:
        raise RuntimeError("cell_features is empty")

    return drug_features, cell_features


def _stack_features(
    keys: List[str],
    feat_dict: Mapping[str, Any],
    dim: int,
    missing_counter: Optional[List[int]] = None,
) -> np.ndarray:
    mat = np.zeros((len(keys), dim), dtype=np.float32)
    for i, k in enumerate(keys):
        vec = feat_dict.get(k)
        if vec is None:
            if missing_counter is not None:
                missing_counter[0] += 1
            continue
        mat[i] = np.asarray(vec, dtype=np.float32)
    return mat


def build_ml_matrix(
    df: pd.DataFrame,
    drug_features: Mapping[str, Any],
    cell_features: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    df = df.copy()
    df["drug1"] = df["drug1"].map(norm_drug)
    df["drug2"] = df["drug2"].map(norm_drug)
    df["cell_line_id"] = df["cell_line_id"].map(norm_cell)
    df["synergy_loewe"] = pd.to_numeric(df["synergy_loewe"], errors="coerce")
    df = df.dropna(subset=["synergy_loewe"]).reset_index(drop=True)

    drug_dim = _infer_dim(drug_features)
    cell_dim = _infer_dim(cell_features)

    d1_ids = df["drug1"].tolist()
    d2_ids = df["drug2"].tolist()
    c_ids = df["cell_line_id"].tolist()
    y = df["synergy_loewe"].to_numpy(dtype=np.float32)

    miss_d1 = [0]
    miss_d2 = [0]
    miss_c = [0]

    X_d1 = _stack_features(d1_ids, drug_features, drug_dim, miss_d1)
    X_d2 = _stack_features(d2_ids, drug_features, drug_dim, miss_d2)
    X_c = _stack_features(c_ids, cell_features, cell_dim, miss_c)
    X = np.concatenate([X_d1, X_d2, X_c], axis=1).astype(np.float32)

    total_drug_queries = len(df) * 2
    missing_drug = miss_d1[0] + miss_d2[0]
    missing_cell = miss_c[0]

    stats = {
        "n_samples": float(len(df)),
        "drug_dim": float(drug_dim),
        "cell_dim": float(cell_dim),
        "total_dim": float(drug_dim * 2 + cell_dim),
        "missing_drug": float(missing_drug),
        "missing_cell": float(missing_cell),
        "missing_drug_rate": float(missing_drug / max(1, total_drug_queries)),
        "missing_cell_rate": float(missing_cell / max(1, len(df))),
    }

    return X, y, stats


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))

    if len(y_true) > 1:
        pcc, p_value = pearsonr(y_true, y_pred)
    else:
        pcc, p_value = 0.0, 1.0

    y_true_bin = (y_true > 0).astype(int)
    y_pred_bin = (y_pred > 0).astype(int)

    try:
        auc = roc_auc_score(y_true_bin, y_pred)
    except ValueError:
        auc = 0.0

    acc = accuracy_score(y_true_bin, y_pred_bin)
    f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
    prec = precision_score(y_true_bin, y_pred_bin, zero_division=0)
    rec = recall_score(y_true_bin, y_pred_bin, zero_division=0)

    return {
        "PCC": float(pcc),
        "PCC_p_value": float(p_value),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "MSE": float(mse),
        "AUC": float(auc),
        "Accuracy": float(acc),
        "F1": float(f1),
        "Precision": float(prec),
        "Recall": float(rec),
    }


def metric_value_for_selection(metrics: Mapping[str, float], selection_metric: str) -> float:
    sm = selection_metric.lower()
    if sm == "pcc":
        return float(metrics["PCC"])
    if sm == "auc":
        return float(metrics["AUC"])
    if sm == "rmse":
        return float(metrics["RMSE"])
    raise ValueError(f"Unsupported selection metric: {selection_metric}")


def is_better(current: float, best: Optional[float], selection_metric: str) -> bool:
    if best is None:
        return True
    sm = selection_metric.lower()
    if sm in HIGHER_IS_BETTER:
        return current > best
    if sm in LOWER_IS_BETTER:
        return current < best
    raise ValueError(f"Unsupported selection metric: {selection_metric}")


def make_inner_split_df(
    train_df: pd.DataFrame,
    split_type: str,
    inner_val_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = train_df.copy().reset_index(drop=True)
    df["drug1"] = df["drug1"].map(norm_drug)
    df["drug2"] = df["drug2"].map(norm_drug)

    rng = np.random.default_rng(seed)

    if split_type == "random":
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_val = max(1, int(len(df) * inner_val_ratio))
        val_idx = set(idx[:n_val].tolist())
        fit_mask = ~df.index.isin(val_idx)
        return df.loc[fit_mask].reset_index(drop=True), df.loc[~fit_mask].reset_index(drop=True)


    all_drugs = np.array(sorted(set(df["drug1"]) | set(df["drug2"])))
    rng.shuffle(all_drugs)
    n_val_drugs = max(1, int(len(all_drugs) * inner_val_ratio))
    val_drugs = set(all_drugs[:n_val_drugs].tolist())
    fit_drugs = set(all_drugs[n_val_drugs:].tolist())

    fit_mask = df.apply(lambda r: (r["drug1"] in fit_drugs) and (r["drug2"] in fit_drugs), axis=1)
    fit_df = df.loc[fit_mask].reset_index(drop=True)
    inner_val_df = df.loc[~fit_mask].reset_index(drop=True)

    if len(fit_df) == 0 or len(inner_val_df) == 0:
        LOGGER.warning("Cold-start inner split degenerated; fallback to random split.")
        return make_inner_split_df(train_df, "random", inner_val_ratio, seed)

    return fit_df, inner_val_df


def get_param_grid(model_name: str) -> List[Dict[str, Any]]:
    if model_name == "rf":
        return [
            {"n_estimators": 300, "max_depth": 16, "max_features": "sqrt"},
            {"n_estimators": 300, "max_depth": 20, "max_features": "sqrt"},
            {"n_estimators": 500, "max_depth": 20, "max_features": "sqrt"},
            {"n_estimators": 500, "max_depth": None, "max_features": "sqrt"},
        ]
    if model_name == "xgboost":
        return [
            {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6},
            {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6},
            {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 8},
            {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 8},
        ]
    if model_name == "svm":
        return [
            {"C": 0.1, "epsilon": 0.0},
            {"C": 1.0, "epsilon": 0.0},
            {"C": 1.0, "epsilon": 0.1},
            {"C": 5.0, "epsilon": 0.1},
        ]
    raise ValueError(f"Unsupported model: {model_name}")


def instantiate_model(model_name: str, params: Dict[str, Any], n_jobs: int, seed: int):
    if model_name == "rf":
        return RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            max_features=params["max_features"],
            n_jobs=n_jobs,
            random_state=seed,
        )

    if model_name == "xgboost":
        if xgb is None:
            raise RuntimeError("xgboost is not installed")
        return xgb.XGBRegressor(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=n_jobs,
            random_state=seed,
            tree_method="hist",   # CPU
            device="cpu",
        )

    if model_name == "svm":
        try:
            base = LinearSVR(
                C=params["C"],
                epsilon=params["epsilon"],
                max_iter=5000,
                random_state=seed,
                dual="auto",
            )
        except TypeError:
            base = LinearSVR(
                C=params["C"],
                epsilon=params["epsilon"],
                max_iter=5000,
                random_state=seed,
            )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", base),
            ]
        )

    raise ValueError(f"Unsupported model: {model_name}")


def fit_predict(
    model_name: str,
    params: Dict[str, Any],
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    n_jobs: int,
    seed: int,
):
    model = instantiate_model(model_name, params, n_jobs=n_jobs, seed=seed)
    model.fit(X_fit, y_fit)
    pred = model.predict(X_eval)
    return model, pred


def save_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    df = pd.DataFrame(
        {
            "y_true_reg": y_true,
            "y_pred_reg": y_pred,
            "y_true_cls": (y_true > 0).astype(int),
            "y_score_cls": y_pred,
        }
    )
    df.to_csv(path, index=False)


def train_one_model(
    model_name: str,
    outer_train_df: pd.DataFrame,
    outer_test_df: pd.DataFrame,
    drug_features: Mapping[str, Any],
    cell_features: Mapping[str, Any],
    args: TrainArgs,
    output_dir: Path,
) -> Dict[str, Any]:
    LOGGER.info("=" * 70)
    LOGGER.info("Training ML baseline: %s", model_name)
    LOGGER.info("=" * 70)

    fit_df, inner_val_df = make_inner_split_df(
        outer_train_df,
        split_type=args.split_type,
        inner_val_ratio=args.inner_val_ratio,
        seed=args.seed,
    )

    split_dir = output_dir / "_inner_split"
    split_dir.mkdir(parents=True, exist_ok=True)
    fit_df.to_csv(split_dir / "fit_train.csv", index=False)
    inner_val_df.to_csv(split_dir / "inner_val.csv", index=False)

    X_fit, y_fit, fit_stats = build_ml_matrix(fit_df, drug_features, cell_features)
    X_val, y_val, val_stats = build_ml_matrix(inner_val_df, drug_features, cell_features)
    X_outer_train, y_outer_train, outer_train_stats = build_ml_matrix(outer_train_df, drug_features, cell_features)
    X_test, y_test, test_stats = build_ml_matrix(outer_test_df, drug_features, cell_features)

    save_json(fit_stats, output_dir / "data_stats_fit_train.json")
    save_json(val_stats, output_dir / "data_stats_inner_val.json")
    save_json(outer_train_stats, output_dir / "data_stats_outer_train.json")
    save_json(test_stats, output_dir / "data_stats_outer_test.json")

    best_params: Optional[Dict[str, Any]] = None
    best_inner_metrics: Optional[Dict[str, Any]] = None
    best_score: Optional[float] = None
    model_selection_records: List[Dict[str, Any]] = []

    for params in get_param_grid(model_name):
        LOGGER.info("Inner-val tuning %s with params=%s", model_name, params)
        _, val_pred = fit_predict(
            model_name=model_name,
            params=params,
            X_fit=X_fit,
            y_fit=y_fit,
            X_eval=X_val,
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        metrics = compute_metrics(y_val, val_pred)
        score = metric_value_for_selection(metrics, args.selection_metric)

        record = {"params": params, "inner_val_metrics": metrics, "selection_score": score}
        model_selection_records.append(record)

        if is_better(score, best_score, args.selection_metric):
            best_score = score
            best_params = params
            best_inner_metrics = metrics

    if best_params is None or best_inner_metrics is None:
        raise RuntimeError(f"Failed to select best params for {model_name}")

    LOGGER.info("Best params for %s: %s", model_name, best_params)
    LOGGER.info("Best inner val metrics for %s: %s", model_name, best_inner_metrics)


    final_model, test_pred = fit_predict(
        model_name=model_name,
        params=best_params,
        X_fit=X_outer_train,
        y_fit=y_outer_train,
        X_eval=X_test,
        n_jobs=args.n_jobs,
        seed=args.seed,
    )

    final_metrics = compute_metrics(y_test, test_pred)

    save_json(best_params, output_dir / "best_params.json")
    save_json(best_inner_metrics, output_dir / "inner_val_metrics.json")
    save_json(
        {
            "model_name": model_name,
            "selection_metric": args.selection_metric,
            "split_type": args.split_type,
            "inner_val_ratio": args.inner_val_ratio,
            "seed": args.seed,
            "best_params": best_params,
            "inner_val_metrics": best_inner_metrics,
            "outer_test_metrics": final_metrics,
            "all_trials": model_selection_records,
            "train_file": str(args.train_file),
            "test_file": str(args.test_file),
            "drug_feature_path": str(args.drug_feature_path),
            "cell_feature_path": str(args.cell_feature_path),
        },
        output_dir / "train_config_and_selection.json",
    )


    save_json(
        {
            "PCC": final_metrics["PCC"],
            "AUC": final_metrics["AUC"],
            "RMSE": final_metrics["RMSE"],
            "MAE": final_metrics["MAE"],
            "MSE": final_metrics["MSE"],
            "Accuracy": final_metrics["Accuracy"],
            "F1": final_metrics["F1"],
            "Precision": final_metrics["Precision"],
            "Recall": final_metrics["Recall"],
            "best_params": best_params,
            "selection_metric": args.selection_metric,
            "inner_val_ratio": args.inner_val_ratio,
            "split_type": args.split_type,
        },
        output_dir / "metrics.json",
    )

    save_predictions(y_test, test_pred, output_dir / "predictions.csv")
    joblib.dump(final_model, output_dir / "model.joblib")

    LOGGER.info("Finished %s. Outer test metrics: %s", model_name, final_metrics)
    return final_metrics


def main() -> None:
    setup_logging()
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Outer Train: %s", args.train_file)
    LOGGER.info("Outer Test : %s", args.test_file)
    LOGGER.info("Output     : %s", args.output_dir)
    LOGGER.info("Split mode : %s", args.split_type)
    LOGGER.info("Seed       : %d", args.seed)

    outer_train_df = pd.read_csv(args.train_file)
    outer_test_df = pd.read_csv(args.test_file)

    drug_features, cell_features = load_feature_assets(
        args.drug_feature_path,
        args.cell_feature_path,
    )

    if args.model == "all":
        to_run = ["rf", "xgboost", "svm"]
    else:
        to_run = [args.model]

    summary: Dict[str, Dict[str, float]] = {}

    for model_name in to_run:
        if model_name == "xgboost" and xgb is None:
            LOGGER.warning("xgboost is not installed, skipping XGBoost.")
            continue

        model_out_dir = args.output_dir / model_name if args.model == "all" else args.output_dir
        model_out_dir.mkdir(parents=True, exist_ok=True)

        metrics = train_one_model(
            model_name=model_name,
            outer_train_df=outer_train_df,
            outer_test_df=outer_test_df,
            drug_features=drug_features,
            cell_features=cell_features,
            args=args,
            output_dir=model_out_dir,
        )
        summary[model_name] = metrics

    save_json(summary, args.output_dir / "metrics_summary.json")


if __name__ == "__main__":
    main()
