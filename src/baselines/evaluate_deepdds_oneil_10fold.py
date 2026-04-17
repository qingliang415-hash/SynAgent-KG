from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.baselines.deepdds_core import DeepDDS_PyG, smiles_to_pyg_graph
from src.baselines.train_deepdds_pyg import (
    CustomDeepDDSDataset,
    custom_collate,
    infer_split_mode,
    make_inner_split_df,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# =========================
# Top-k helpers (aligned to current SynAgent-KG external protocol)
# =========================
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


def _fmt_mean_std(values: List[float]) -> str:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "nan ± nan"
    return f"{np.mean(arr):.4f} ± {np.std(arr, ddof=0):.4f}"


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
    d["label"] = (pd.to_numeric(d[y_col], errors="coerce") >= threshold).astype(int)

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
                }
            )
        )
        d["label"] = (pd.to_numeric(d[y_col], errors="coerce") >= threshold).astype(int)

    per_cell_rows = []
    global_base_pos_rate = float(d["label"].mean()) if len(d) > 0 else np.nan

    for cell, g in d.groupby("cell_line_id"):
        g = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        rels = g["label"].to_numpy(dtype=int)
        if len(rels) == 0:
            continue

        cell_base_pos_rate = float(rels.mean())

        row = {
            "cell_line_id": cell,
            "n": int(len(g)),
            "base_pos_rate": cell_base_pos_rate,
        }

        for k in ks:
            kk = min(k, len(rels))
            row[f"Precision@{k}"] = float(rels[:kk].mean()) if kk > 0 else float("nan")
            row[f"NDCG@{k}"] = _ndcg_at_k(rels, kk) if kk > 0 else float("nan")

        for p in fracs:
            topn = max(1, int(np.ceil(len(rels) * p)))
            top_pos_rate = float(rels[:topn].mean())
            row[f"EF@{int(p*100)}%"] = (
                float(top_pos_rate / cell_base_pos_rate) if cell_base_pos_rate > 0 else float("nan")
            )

        per_cell_rows.append(row)

    per_cell_df = pd.DataFrame(per_cell_rows)

    summary = {}
    if not per_cell_df.empty:
        for col in per_cell_df.columns:
            if col in ("cell_line_id", "n", "base_pos_rate"):
                continue
            vals = per_cell_df[col].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            summary[col] = (float(vals.mean()), float(vals.std(ddof=0)))

    return {
        "global_base_pos_rate": global_base_pos_rate,
        "summary": summary,
    }


def summarize_topk_strict(fold_topk_list_by_subset: dict, subset_names: list[str]) -> dict:
    out = {}
    for subset in subset_names:
        summaries = fold_topk_list_by_subset.get(subset, [])
        subset_out = {}
        for metric in TOPK_FIELDS_ORDER:
            fold_vals = []
            for s in summaries:
                if metric in s:
                    mean_over_cells, _std_over_cells = s[metric]
                    fold_vals.append(float(mean_over_cells))
            subset_out[metric] = _fmt_mean_std(fold_vals)
        out[subset] = subset_out
    return out


# =========================
# Core helpers
# =========================
def load_cell_features(cell_feature_path: Path) -> Dict[str, np.ndarray]:
    with open(cell_feature_path, "rb") as f:
        raw_cell_features = pickle.load(f)

    cell_features = {}
    for k, v in raw_cell_features.items():
        if isinstance(k, str) and k.startswith("__"):
            continue
        try:
            arr = np.asarray(v, dtype=np.float32)
            if arr.ndim == 1:
                cell_features[str(k).strip()] = arr
        except Exception:
            continue

    if not cell_features:
        raise RuntimeError(f"Cell feature file is empty after filtering metadata keys: {cell_feature_path}")

    return cell_features


def build_graph_map(oneil_df: pd.DataFrame, smiles_map: Dict[str, str]) -> Dict[str, object]:
    all_drugs = set(oneil_df["drug1"].astype(str).str.strip()) | set(oneil_df["drug2"].astype(str).str.strip())
    graph_map = {}
    for drug in sorted(all_drugs):
        if drug in smiles_map:
            graph_map[str(drug).strip()] = smiles_to_pyg_graph(smiles_map[drug])
    return graph_map


def safe_auc(y_true_binary: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true_binary)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true_binary, y_score))
    except Exception:
        return float("nan")


def safe_pcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    try:
        return float(pearsonr(y_true, y_pred)[0])
    except Exception:
        return float("nan")


def run_deepdds_oneil_10fold_eval(args):
    base_result_dir = Path(args.base_result_dir)
    oneil_full_path = Path(args.oneil_path)
    kfold_data_dir = Path(args.kfold_data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_root = output_dir / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    logger.info("Using device: %s", device)

    if not oneil_full_path.exists():
        raise FileNotFoundError(f"O'Neil csv not found: {oneil_full_path}")

    with open(Path(args.smiles_map_path), "rb") as f:
        smiles_map = pickle.load(f)

    oneil_df = pd.read_csv(oneil_full_path).reset_index(drop=True)
    oneil_df["drug1"] = oneil_df["drug1"].astype(str).str.strip()
    oneil_df["drug2"] = oneil_df["drug2"].astype(str).str.strip()
    oneil_df["cell_line_id"] = oneil_df["cell_line_id"].astype(str).str.strip()
    oneil_df["synergy_loewe"] = pd.to_numeric(oneil_df["synergy_loewe"], errors="coerce")

    # Global drug coverage report (same for all folds)
    oneil_drugs = set(oneil_df["drug1"]) | set(oneil_df["drug2"])
    covered_drugs = sorted([d for d in oneil_drugs if d in smiles_map])
    missing_drugs = sorted([d for d in oneil_drugs if d not in smiles_map])

    graph_map = build_graph_map(oneil_df, smiles_map)
    if len(graph_map) > 0:
        sample_mol = next(iter(graph_map.values()))
    else:
        sample_mol = smiles_to_pyg_graph("C")
    atom_dim = sample_mol.x.shape[1]

    subset_names = ["Subset_A_Both_Seen", "Subset_B_One_Unseen", "Subset_C_Both_Unseen", "Overall_ONeil"]
    fold_metrics = {k: [] for k in subset_names}
    fold_topk = {k: [] for k in subset_names}
    fold_topk_strong = {k: [] for k in subset_names}
    fold_rows = []
    coverage_report = {
        "oneil_total_unique_drugs": int(len(oneil_drugs)),
        "oneil_covered_unique_drugs": int(len(covered_drugs)),
        "oneil_missing_unique_drugs": int(len(missing_drugs)),
        "missing_drug_names": missing_drugs,
        "per_fold": {},
    }

    for fold in range(args.num_folds):
        checkpoint_path = base_result_dir / f"fold_{fold}" / "best_model.pt"
        fold_train_path = kfold_data_dir / f"fold_{fold}" / "train_cold_start.csv"

        if not checkpoint_path.exists() or not fold_train_path.exists():
            logger.warning("Skip fold %d: missing checkpoint or train csv", fold)
            continue

        logger.info("-" * 80)
        logger.info("Evaluating DeepDDS fold %d", fold)

        ckpt = torch.load(checkpoint_path, map_location=device)
        cfg = ckpt.get("config", {})

        fold_target_stats = {
            "mean": float(ckpt["mean"]),
            "std": float(ckpt["std"]),
        }

        # Align seen-drug definition with actual fit_train used during training
        outer_train_df = pd.read_csv(fold_train_path)
        split_mode = cfg.get("split_mode", None) or infer_split_mode(fold_train_path)
        # inner_val_ratio = float(cfg.get("inner_val_ratio", args.inner_val_ratio))
        inner_val_ratio = float(cfg.get("inner_val_ratio", getattr(args, "inner_val_ratio", 0.1)))
        fit_df, _inner_val_df = make_inner_split_df(
            outer_train_df,
            mode=split_mode,
            val_ratio=inner_val_ratio,
            seed=args.seed,
        )

        seen_drugs = set(fit_df["drug1"].dropna().astype(str).str.strip()) | set(
            fit_df["drug2"].dropna().astype(str).str.strip()
        )
        logger.info("Fold %d seen drugs from fit_train: %d", fold, len(seen_drugs))

        cell_feature_path = Path(cfg["cell_feature_path"])
        cell_features = load_cell_features(cell_feature_path)
        cell_dim = len(next(iter(cell_features.values())))

        # Cell coverage report
        oneil_cells = sorted(oneil_df["cell_line_id"].dropna().astype(str).str.strip().unique().tolist())
        covered_cells = [c for c in oneil_cells if c in cell_features]
        missing_cells = [c for c in oneil_cells if c not in cell_features]
        coverage_report["per_fold"][str(fold)] = {
            "cell_feature_path": str(cell_feature_path),
            "oneil_total_unique_cells": int(len(oneil_cells)),
            "oneil_covered_unique_cells": int(len(covered_cells)),
            "oneil_missing_unique_cells": int(len(missing_cells)),
            "missing_cell_names": missing_cells,
        }

        # Build dataset / loader using fold-specific target stats
        oneil_ds = CustomDeepDDSDataset(
            oneil_df,
            graph_map,
            cell_features,
            target_stats=fold_target_stats,
        )
        oneil_loader = DataLoader(
            oneil_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=custom_collate,
            num_workers=args.num_workers,
        )

        # Build model from checkpoint config
        model = DeepDDS_PyG(
            atom_feature_dim=atom_dim,
            cell_line_dim=cell_dim,
            gnn_hidden_dim=int(cfg.get("gnn_hidden_dim", 256)),
            gnn_num_layers=int(cfg.get("gnn_num_layers", 3)),
            cell_mlp_dim=int(cfg.get("context_output_channels", 256)),
            fc_hidden_dims=list(cfg.get("head_hidden_channels", [1024, 512, 128])),
            dropout=float(cfg.get("dropout_rate", 0.2)),
            heads=int(cfg.get("heads", 4)),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        pred_scaled_list = []
        raw_label_list = []
        with torch.no_grad():
            for mol1, mol2, cell, _label_norm, raw_label in oneil_loader:
                mol1 = mol1.to(device)
                mol2 = mol2.to(device)
                cell = cell.to(device)

                out = model(
                    mol1.x, mol1.edge_index, mol1.edge_attr, mol1.batch,
                    mol2.x, mol2.edge_index, mol2.edge_attr, mol2.batch,
                    cell,
                ).view(-1)

                pred_scaled_list.append(out.detach().cpu().numpy())
                raw_label_list.append(raw_label.detach().cpu().numpy())

        y_pred_scaled = np.concatenate(pred_scaled_list, axis=0)
        y_true_raw = np.concatenate(raw_label_list, axis=0)
        y_pred_raw = y_pred_scaled * fold_target_stats["std"] + fold_target_stats["mean"]

        pred_full = oneil_df[["drug1", "drug2", "cell_line_id"]].copy()
        pred_full["y_true_raw"] = y_true_raw
        pred_full["y_pred_raw"] = y_pred_raw
        pred_full["fold"] = fold

        d1_seen = pred_full["drug1"].isin(seen_drugs)
        d2_seen = pred_full["drug2"].isin(seen_drugs)
        seen_count = d1_seen.astype(int) + d2_seen.astype(int)

        masks = {
            "Overall_ONeil": np.ones(len(pred_full), dtype=bool),
            "Subset_A_Both_Seen": (seen_count == 2).to_numpy(),
            "Subset_B_One_Unseen": (seen_count == 1).to_numpy(),
            "Subset_C_Both_Unseen": (seen_count == 0).to_numpy(),
        }

        pred_out_dir = pred_root / f"fold_{fold}"
        pred_out_dir.mkdir(parents=True, exist_ok=True)

        for subset_name in subset_names:
            mask = masks[subset_name]
            if mask.sum() == 0:
                continue

            sub_df = pred_full.loc[mask, ["drug1", "drug2", "cell_line_id", "y_true_raw", "y_pred_raw"]].copy()
            sub_df.to_csv(pred_out_dir / f"{subset_name}.csv", index=False)

            y_t = sub_df["y_true_raw"].to_numpy(dtype=float)
            y_p = sub_df["y_pred_raw"].to_numpy(dtype=float)

            mse = float(mean_squared_error(y_t, y_p))
            rmse = float(np.sqrt(mse))
            pcc = safe_pcc(y_t, y_p)
            # Align binary threshold with current SynAgent-KG external protocol for fair comparison
            bin_y = (y_t >= args.classification_threshold).astype(int)
            auc = safe_auc(bin_y, y_p)

            metrics = {
                "PCC": pcc,
                "AUC": auc,
                "RMSE": rmse,
                "MSE": mse,
            }
            fold_metrics[subset_name].append(metrics)

            fold_rows.append(
                {
                    "fold": fold,
                    "subset": subset_name,
                    "n_samples": int(len(sub_df)),
                    **metrics,
                }
            )

            logger.info(
                "fold=%d | %-20s | n=%5d | PCC=%.4f | AUC=%.4f | RMSE=%.4f",
                fold,
                subset_name,
                len(sub_df),
                pcc if np.isfinite(pcc) else float("nan"),
                auc if np.isfinite(auc) else float("nan"),
                rmse,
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

            topk_res_strong = compute_topk_by_cellline(
                sub_df,
                score_col="y_pred_raw",
                y_col="y_true_raw",
                threshold=10.0,
                ks=(10, 50, 100),
                fracs=(0.01, 0.05),
                dedup_pair=True,
            )
            fold_topk_strong[subset_name].append(topk_res_strong["summary"])

    # Save fold-level csv
    fold_metrics_df = pd.DataFrame(fold_rows)
    fold_metrics_csv = output_dir / "oneil_external_fold_metrics.csv"
    fold_metrics_df.to_csv(fold_metrics_csv, index=False)

    # Save main summary
    summary_results = {}
    for subset_name, metrics_list in fold_metrics.items():
        if not metrics_list:
            continue
        summary_results[subset_name] = {
            "PCC": _fmt_mean_std([m["PCC"] for m in metrics_list]),
            "AUC": _fmt_mean_std([m["AUC"] for m in metrics_list]),
            "RMSE": _fmt_mean_std([m["RMSE"] for m in metrics_list]),
            "MSE": _fmt_mean_std([m["MSE"] for m in metrics_list]),
        }

    summary_json = output_dir / "oneil_10fold_summary_dynamic.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=4, ensure_ascii=False)

    topk_summary = summarize_topk_strict(fold_topk, subset_names)
    topk_json = output_dir / "oneil_topk_10fold_summary_dynamic.json"
    with open(topk_json, "w", encoding="utf-8") as f:
        json.dump(topk_summary, f, indent=4, ensure_ascii=False)

    topk_strong_summary = summarize_topk_strict(fold_topk_strong, subset_names)
    topk_strong_json = output_dir / "oneil_topk_strong_10fold_summary_dynamic.json"
    with open(topk_strong_json, "w", encoding="utf-8") as f:
        json.dump(topk_strong_summary, f, indent=4, ensure_ascii=False)

    coverage_json = output_dir / "oneil_coverage_report.json"
    with open(coverage_json, "w", encoding="utf-8") as f:
        json.dump(coverage_report, f, indent=4, ensure_ascii=False)

    print("\n================ DeepDDS O'Neil External 10-Fold Summary ================\n")
    for subset_name, metrics_dict in summary_results.items():
        print(f"[{subset_name}]")
        for k, v in metrics_dict.items():
            print(f"  {k}: {v}")
        print()

    print(f"[OK] Saved fold metrics to: {fold_metrics_csv}")
    print(f"[OK] Saved summary to:      {summary_json}")
    print(f"[OK] Saved top-k to:        {topk_json}")
    print(f"[OK] Saved strong top-k to: {topk_strong_json}")
    print(f"[OK] Saved coverage to:     {coverage_json}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_result_dir", type=str, default="results_cv_corrected/cold_start/deepdds")
    parser.add_argument("--kfold_data_dir", type=str, default="data/processed/kfold/cold_start")
    parser.add_argument("--oneil_path", type=str, default="data/processed/external_test_oneil.csv")
    parser.add_argument("--output_dir", type=str, default="results_external_deepdds/oneil_dynamic")
    parser.add_argument("--inner_val_ratio", type=float, default=0.1)
    parser.add_argument("--smiles_map_path", type=str, default="data/processed/drug_smiles_map.pkl")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--classification_threshold", type=float, default=0.0)
    parser.add_argument("--num_folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_deepdds_oneil_10fold_eval(args)
