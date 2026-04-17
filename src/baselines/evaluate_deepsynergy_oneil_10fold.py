from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# ChemicalX ↔ TorchDrug compatibility patch
import torchdrug.data  # type: ignore

try:
    if not hasattr(torchdrug.data.Molecule, "dummy_atom"):
        torchdrug.data.Molecule.dummy_atom = torchdrug.data.Molecule.dummy_mol.GetAtomWithIdx(0)
except Exception as e:
    print(f"[WARN] torchdrug compatibility patch failed (can ignore): {e}")

from chemicalx.models import DeepSynergy
from src.baselines.train_chemicalx import (
    DrugCombDataset,
    collate_fn,
    build_model,
    load_feature_assets,
)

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
    d["label"] = (d[y_col] > threshold).astype(int)

    if dedup_pair:
        d["pair_key"] = d.apply(
            lambda r: "||".join(sorted([str(r["drug1"]), str(r["drug2"])])),
            axis=1,
        )
        d = (
            d.groupby(["pair_key", "cell_line_id"], as_index=False)
            .agg(
                {
                    "drug1": "first",
                    "drug2": "first",
                    y_col: "mean",
                    score_col: "mean",
                    "label": "mean",
                }
            )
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
            row[f"EF@{int(p*100)}%"] = float(top_pos_rate / base_pos_rate) if base_pos_rate > 0 else float("nan")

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


@torch.no_grad()
def predict_subset(
    model,
    loader,
    device,
    target_mean: float,
    target_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds_scaled = []
    labels_raw = []

    for batch in loader:
        d1 = batch["drug1_features"].to(device)
        d2 = batch["drug2_features"].to(device)
        c = batch["context_features"].to(device)
        raw_labels = batch["raw_label"].cpu().numpy()

        # symmetric average
        out1 = model(d1, d2, c).view(-1)
        out2 = model(d2, d1, c).view(-1)
        out = 0.5 * (out1 + out2)

        preds_scaled.append(out.detach().cpu().numpy())
        labels_raw.append(raw_labels)

    preds_scaled = np.concatenate(preds_scaled).reshape(-1)
    labels_raw = np.concatenate(labels_raw).reshape(-1)
    preds_raw = preds_scaled * target_std + target_mean
    return preds_raw, labels_raw


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    pcc = float(pearsonr(y_true, y_pred)[0]) if len(y_true) > 1 else 0.0
    try:
        auc = float(roc_auc_score((y_true > 0).astype(int), y_pred))
    except Exception:
        auc = 0.5
    return {"PCC": pcc, "AUC": auc, "RMSE": rmse, "MSE": mse}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DeepSynergy checkpoints on O'Neil external dataset")
    parser.add_argument("--base_result_dir", type=str, required=True, help="e.g. results_cv_deepsynergy/cold_start/deepsynergy")
    parser.add_argument("--kfold_data_dir", type=str, default="data/processed/kfold/cold_start")
    parser.add_argument("--oneil_path", type=str, default="data/processed/external_test_oneil.csv")
    parser.add_argument("--output_dir", type=str, required=True, help="e.g. results_external_deepsynergy/oneil_dynamic")
    parser.add_argument("--num_folds", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--classification_threshold", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def run_deepsynergy_oneil_10fold_eval(args):
    base_result_dir = Path(args.base_result_dir)
    kfold_data_dir = Path(args.kfold_data_dir)
    oneil_full_path = Path(args.oneil_path)
    output_dir = Path(args.output_dir)
    pred_root = output_dir / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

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

    for fold in range(args.num_folds):
        ckpt_path = base_result_dir / f"fold_{fold}" / "best_model.pt"
        fold_train_path = kfold_data_dir / f"fold_{fold}" / "train_cold_start.csv"

        if not ckpt_path.exists() or not fold_train_path.exists():
            logger.warning("Skip fold %d: missing checkpoint or fold train csv", fold)
            continue

        logger.info("-" * 70)
        logger.info("Evaluating DeepSynergy fold %d", fold)

        checkpoint = torch.load(ckpt_path, map_location=device)
        config = checkpoint["config"]
        model_config = config["model_config"]

        drug_feature_path = Path(config["drug_feature_path"])
        cell_feature_path = Path(config["cell_feature_path"])
        drug_features, cell_features = load_feature_assets(drug_feature_path, cell_feature_path)

        fold_train_df = pd.read_csv(fold_train_path)
        seen_drugs = set(fold_train_df["drug1"].dropna().astype(str).str.strip().str.lower()) | \
                     set(fold_train_df["drug2"].dropna().astype(str).str.strip().str.lower())

        target_mean = float(checkpoint["target_mean"])
        target_std = float(checkpoint["target_std"])

        # build once for full O'Neil
        oneil_ds = DrugCombDataset(
            oneil_df.copy(),
            drug_features,
            cell_features,
            target_stats={"mean": target_mean, "std": target_std},
        )
        oneil_loader = DataLoader(
            oneil_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=False,
        )

        model = build_model(
            model_config,
            model_config["drug_dim"],
            model_config["context_dim"],
            device,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        preds_raw, labels_raw = predict_subset(
            model=model,
            loader=oneil_loader,
            device=device,
            target_mean=target_mean,
            target_std=target_std,
        )

        pred_full = oneil_df[["drug1", "drug2", "cell_line_id"]].copy()
        pred_full["y_true_raw"] = labels_raw
        pred_full["y_pred_raw"] = preds_raw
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

    # save fold metrics csv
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

    print("\n================ DeepSynergy O'Neil External 10-Fold Summary ================\n")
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
    run_deepsynergy_oneil_10fold_eval(args)
