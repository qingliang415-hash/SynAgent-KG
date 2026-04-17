from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Any, Mapping, Optional

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TOPK_FIELDS_ORDER = [
    "EF@1%",
    "EF@5%",
    "NDCG@10",
    "NDCG@100",
    "NDCG@50",
    "Precision@10",
    "Precision@100",
    "Precision@50",
]


def _fmt_mean_std(values):
    if len(values) == 0:
        return "nan ± nan"
    return f"{np.mean(values):.4f} ± {np.std(values, ddof=0):.4f}"


def norm_drug(x: Any) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().lower()


def norm_cell(x: Any) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_feature_assets(drug_feature_path: Path, cell_feature_path: Path):
    raw_drug = load_pickle(drug_feature_path)
    raw_cell = load_pickle(cell_feature_path)

    if not isinstance(raw_drug, dict):
        raise ValueError(f"{drug_feature_path} is not a dict")
    if not isinstance(raw_cell, dict):
        raise ValueError(f"{cell_feature_path} is not a dict")

    drug_features = {}
    for k, v in raw_drug.items():
        nk = norm_drug(k)
        if not nk:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.ndim == 1:
            drug_features[nk] = arr

    cell_features = {}
    for k, v in raw_cell.items():
        if isinstance(k, str) and k.startswith("__"):
            continue
        nk = norm_cell(k)
        if not nk:
            continue
        arr = np.asarray(v, dtype=np.float32)
        if arr.ndim == 1:
            cell_features[nk] = arr

    return drug_features, cell_features


def _infer_dim(feat_dict: Mapping[str, Any]) -> int:
    sample = next(iter(feat_dict.values()))
    arr = np.asarray(sample, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D feature, got shape={arr.shape}")
    return int(arr.shape[0])


def _stack_features(keys: List[str], feat_dict: Mapping[str, Any], dim: int) -> np.ndarray:
    mat = np.zeros((len(keys), dim), dtype=np.float32)
    for i, k in enumerate(keys):
        vec = feat_dict.get(k)
        if vec is None:
            continue
        mat[i] = np.asarray(vec, dtype=np.float32)
    return mat


def build_ml_matrix(df: pd.DataFrame, drug_features: Mapping[str, Any], cell_features: Mapping[str, Any]):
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

    X_d1 = _stack_features(d1_ids, drug_features, drug_dim)
    X_d2 = _stack_features(d2_ids, drug_features, drug_dim)
    X_c = _stack_features(c_ids, cell_features, cell_dim)
    X = np.concatenate([X_d1, X_d2, X_c], axis=1).astype(np.float32)
    y = df["synergy_loewe"].to_numpy(dtype=np.float32)
    return X, y


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    pcc = float(pearsonr(y_true, y_pred)[0]) if len(y_true) > 1 else 0.0
    try:
        auc = float(roc_auc_score((y_true > 0).astype(int), y_pred))
    except Exception:
        auc = 0.5
    return {"PCC": pcc, "AUC": auc, "RMSE": rmse, "MSE": mse}


def _ndcg_at_k(rels: np.ndarray, k: int) -> float:
    k = min(k, len(rels))
    if k <= 0:
        return float("nan")
    gains = (2 ** rels[:k] - 1.0) / np.log2(np.arange(2, k + 2))
    dcg = float(gains.sum())
    ideal = np.sort(rels)[::-1]
    ideal_gains = (2 ** ideal[:k] - 1.0) / np.log2(np.arange(2, k + 2))
    idcg = float(ideal_gains.sum())
    return float(dcg / idcg) if idcg > 0 else 0.0

def compute_topk_by_cellline(
    df: pd.DataFrame,
    score_col: str = "y_pred_raw",
    y_col: str = "y_true_raw",
    threshold: float = 0.0,
    ks=(10, 50, 100),
    fracs=(0.01, 0.05),
    dedup_pair: bool = True,
) -> dict:
    d = df.copy()

    required_cols = {"drug1", "drug2", "cell_line_id", score_col, y_col}
    missing_cols = [c for c in required_cols if c not in d.columns]
    if missing_cols:
        raise KeyError(
            f"Missing required columns in compute_topk_by_cellline: {missing_cols}. "
            f"Available columns: {list(d.columns)}"
        )

    d["label"] = (d[y_col] > threshold).astype(int)

    if dedup_pair:
        d["pair_key"] = d.apply(
            lambda r: "||".join(sorted([str(r["drug1"]), str(r["drug2"])])),
            axis=1,
        )

        agg_spec = {
            "drug1": "first",
            "drug2": "first",
            y_col: "mean",
            score_col: "mean",
            "label": "mean",
        }


        if y_col == score_col:
            agg_spec = {
                "drug1": "first",
                "drug2": "first",
                y_col: "mean",
                "label": "mean",
            }

        d = (
            d.groupby(["pair_key", "cell_line_id"], as_index=False)
            .agg(agg_spec)
        )
        d["label"] = (d["label"] >= 0.5).astype(int)

    base_pos_rate = float(d["label"].mean()) if len(d) > 0 else 0.0

    per_cell = []
    for cell, g in d.groupby("cell_line_id"):
        g = g.sort_values(score_col, ascending=False)
        rels = g["label"].to_numpy(dtype=int)
        if len(rels) == 0:
            continue

        row = {"cell_line_id": cell, "n": int(len(g))}

        for k in ks:
            kk = min(k, len(rels))
            row[f"Precision@{k}"] = float(rels[:kk].mean()) if kk > 0 else float("nan")
            row[f"NDCG@{k}"] = _ndcg_at_k(rels, kk) if kk > 0 else float("nan")

        for p in fracs:
            topn = max(1, int(np.ceil(len(rels) * p)))
            top_pos_rate = float(rels[:topn].mean())
            row[f"EF@{int(p * 100)}%"] = (
                float(top_pos_rate / base_pos_rate) if base_pos_rate > 0 else float("nan")
            )

        per_cell.append(row)

    per_cell_df = pd.DataFrame(per_cell)

    summary = {}
    if not per_cell_df.empty:
        for col in per_cell_df.columns:
            if col in ("cell_line_id", "n"):
                continue
            vals = per_cell_df[col].dropna().to_numpy(dtype=float)
            if len(vals) > 0:
                summary[col] = (float(vals.mean()), float(vals.std(ddof=0)))

    return {"summary": summary}


def summarize_topk_strict(fold_topk_by_subset: dict, subset_names: List[str]) -> dict:
    out = {}
    for subset in subset_names:
        fold_summaries = fold_topk_by_subset.get(subset, [])
        out[subset] = {}
        for metric in TOPK_FIELDS_ORDER:
            vals = []
            for s in fold_summaries:
                if metric in s:
                    mean_over_cells, _ = s[metric]
                    vals.append(float(mean_over_cells))
            out[subset][metric] = _fmt_mean_std(vals)
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ML baseline checkpoints on O'Neil external dataset")
    parser.add_argument("--model_name", type=str, required=True, choices=["rf", "xgboost", "svm"])
    parser.add_argument("--base_result_dir", type=str, required=True, help="e.g. results_cv_ml_inner_outer/cold_start/rf")
    parser.add_argument("--kfold_data_dir", type=str, default="data/processed/kfold/cold_start")
    parser.add_argument("--oneil_path", type=str, default="data/processed/external_test_oneil.csv")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--drug_feature_path", type=str, default="data/processed/drug_ecfp_fingerprints.pkl")
    parser.add_argument("--cell_feature_path", type=str, default="data/processed/cell_line_features.pkl")
    parser.add_argument("--num_folds", type=int, default=10)
    parser.add_argument("--classification_threshold", type=float, default=0.0)
    return parser.parse_args()


def run_ml_oneil_10fold_eval(args):
    base_result_dir = Path(args.base_result_dir)
    kfold_data_dir = Path(args.kfold_data_dir)
    oneil_full_path = Path(args.oneil_path)
    output_dir = Path(args.output_dir)
    pred_root = output_dir / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    drug_features, cell_features = load_feature_assets(
        Path(args.drug_feature_path),
        Path(args.cell_feature_path),
    )

    subset_names = ["Subset_A_Both_Seen", "Subset_B_One_Unseen", "Subset_C_Both_Unseen", "Overall_ONeil"]
    fold_metrics = {k: [] for k in subset_names}
    fold_topk = {k: [] for k in subset_names}
    fold_topk_strong = {k: [] for k in subset_names}
    per_fold_rows: List[Dict[str, Any]] = []

    oneil_df = pd.read_csv(oneil_full_path).reset_index(drop=True)
    oneil_df["drug1"] = oneil_df["drug1"].astype(str).str.strip()
    oneil_df["drug2"] = oneil_df["drug2"].astype(str).str.strip()
    oneil_df["cell_line_id"] = oneil_df["cell_line_id"].astype(str).str.strip()
    oneil_df["synergy_loewe"] = pd.to_numeric(oneil_df["synergy_loewe"], errors="coerce")

    X_all, y_all = build_ml_matrix(oneil_df, drug_features, cell_features)

    for fold in range(args.num_folds):
        model_path = base_result_dir / f"fold_{fold}" / "model.joblib"
        fold_train_path = kfold_data_dir / f"fold_{fold}" / "train_cold_start.csv"

        if not model_path.exists() or not fold_train_path.exists():
            logger.warning("Skip fold %d: missing model.joblib or fold train csv", fold)
            continue

        logger.info("-" * 70)
        logger.info("Evaluating %s fold %d", args.model_name, fold)

        model = joblib.load(model_path)

        fold_train_df = pd.read_csv(fold_train_path)
        seen_drugs = set(fold_train_df["drug1"].dropna().astype(str).str.strip().str.lower()) | \
                     set(fold_train_df["drug2"].dropna().astype(str).str.strip().str.lower())

        y_pred = model.predict(X_all)

        pred_full = oneil_df[["drug1", "drug2", "cell_line_id"]].copy()
        pred_full["y_true_raw"] = y_all
        pred_full["y_pred_raw"] = y_pred
        pred_full["fold"] = fold

        d1_seen = pred_full["drug1"].str.lower().isin(seen_drugs)
        d2_seen = pred_full["drug2"].str.lower().isin(seen_drugs)
        seen_count = d1_seen.astype(int) + d2_seen.astype(int)

        masks = {
            "Overall_ONeil": np.ones(len(pred_full), dtype=bool),
            "Subset_A_Both_Seen": (seen_count == 2).to_numpy(),
            "Subset_B_One_Unseen": (seen_count == 1).to_numpy(),
            "Subset_C_Both_Unseen": (seen_count == 0).to_numpy(),
        }

        subset_pred_dir = pred_root / f"fold_{fold}"
        subset_pred_dir.mkdir(parents=True, exist_ok=True)

        for subset_name in subset_names:
            mask = masks[subset_name]
            if mask.sum() == 0:
                continue

            sub_df = pred_full.loc[mask, ["drug1", "drug2", "cell_line_id", "y_true_raw", "y_pred_raw"]].copy()
            sub_df.to_csv(subset_pred_dir / f"{subset_name}.csv", index=False)

            metrics = compute_metrics(
                sub_df["y_true_raw"].to_numpy(dtype=float),
                sub_df["y_pred_raw"].to_numpy(dtype=float),
            )
            fold_metrics[subset_name].append(metrics)

            per_fold_rows.append(
                {
                    "fold": fold,
                    "subset": subset_name,
                    "n_samples": len(sub_df),
                    **metrics,
                }
            )

            topk_res = compute_topk_by_cellline(
                sub_df,
                score_col="y_pred_raw",
                y_col="y_true_raw",
                threshold=0.0,
                ks=(10, 50, 100),
                fracs=(0.01, 0.05),
                dedup_pair=True,
            )
            fold_topk[subset_name].append(topk_res["summary"])

            topk_strong_res = compute_topk_by_cellline(
                sub_df,
                score_col="y_pred_raw",
                y_col="y_true_raw",
                threshold=10.0,
                ks=(10, 50, 100),
                fracs=(0.01, 0.05),
                dedup_pair=True,
            )
            fold_topk_strong[subset_name].append(topk_strong_res["summary"])

    fold_metrics_df = pd.DataFrame(per_fold_rows)
    fold_metrics_csv = output_dir / "oneil_external_fold_metrics.csv"
    fold_metrics_df.to_csv(fold_metrics_csv, index=False)

    summary_results = {}
    for subset_name, metrics_list in fold_metrics.items():
        if not metrics_list:
            continue
        pcc_list = [m["PCC"] for m in metrics_list]
        auc_list = [m["AUC"] for m in metrics_list]
        rmse_list = [m["RMSE"] for m in metrics_list]
        mse_list = [m["MSE"] for m in metrics_list]
        summary_results[subset_name] = {
            "PCC": _fmt_mean_std(pcc_list),
            "AUC": _fmt_mean_std(auc_list),
            "RMSE": _fmt_mean_std(rmse_list),
            "MSE": _fmt_mean_std(mse_list),
        }

    out_json = output_dir / "oneil_10fold_summary_dynamic.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=4, ensure_ascii=False)

    topk_json = output_dir / "oneil_topk_10fold_summary_dynamic.json"
    with open(topk_json, "w", encoding="utf-8") as f:
        json.dump(summarize_topk_strict(fold_topk, subset_names), f, indent=4, ensure_ascii=False)

    topk_strong_json = output_dir / "oneil_topk_strong_10fold_summary_dynamic.json"
    with open(topk_strong_json, "w", encoding="utf-8") as f:
        json.dump(summarize_topk_strict(fold_topk_strong, subset_names), f, indent=4, ensure_ascii=False)

    print(f"\n================ {args.model_name} O'Neil External 10-Fold Summary ================\n")
    for subset_name, metrics_dict in summary_results.items():
        print(f"[{subset_name}]")
        for k, v in metrics_dict.items():
            print(f"  {k}: {v}")
        print()

    print(f"[OK] Saved fold metrics to: {fold_metrics_csv}")
    print(f"[OK] Saved summary to:      {out_json}")
    print(f"[OK] Saved top-k to:        {topk_json}")
    print(f"[OK] Saved strong top-k to: {topk_strong_json}")


if __name__ == "__main__":
    args = parse_args()
    run_ml_oneil_10fold_eval(args)
