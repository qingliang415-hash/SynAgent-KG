# src/baselines/train_chemicalx.py
from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# ChemicalX / TorchDrug compatibility patch
import torchdrug.data  # type: ignore

try:
    if not hasattr(torchdrug.data.Molecule, "dummy_atom"):
        torchdrug.data.Molecule.dummy_atom = torchdrug.data.Molecule.dummy_mol.GetAtomWithIdx(0)
except Exception as e:
    print(f"Compatibility patch warning (can ignore): {e}")

try:
    from chemicalx.models import DeepSynergy
except ImportError as e:
    raise ImportError("ChemicalX is required: pip install chemicalx") from e

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def norm_drug(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip().lower()


def norm_cell(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


class DrugCombDataset(Dataset):
    """ChemicalX / DeepSynergy format dataset."""

    def __init__(
        self,
        df: pd.DataFrame,
        drug_features: Dict[str, np.ndarray],
        cell_features: Dict[str, np.ndarray],
        target_stats: Optional[Dict[str, float]] = None,
    ):
        self.df = df.copy().reset_index(drop=True)
        self.df["drug1"] = self.df["drug1"].map(norm_drug)
        self.df["drug2"] = self.df["drug2"].map(norm_drug)
        self.df["cell_line_id"] = self.df["cell_line_id"].map(norm_cell)
        self.df["synergy_loewe"] = pd.to_numeric(self.df["synergy_loewe"], errors="coerce")
        self.df = self.df.dropna(subset=["synergy_loewe"]).reset_index(drop=True)

        self.drug_features = drug_features
        self.cell_features = cell_features

        if target_stats is None:
            mean = float(self.df["synergy_loewe"].mean())
            std = float(self.df["synergy_loewe"].std())
            if (not np.isfinite(std)) or std < 1e-8:
                std = 1.0
            self.target_stats = {"mean": mean, "std": std}
        else:
            mean = float(target_stats["mean"])
            std = float(target_stats["std"])
            if (not np.isfinite(std)) or std < 1e-8:
                std = 1.0
            self.target_stats = {"mean": mean, "std": std}

        self.target_mean = self.target_stats["mean"]
        self.target_std = self.target_stats["std"]

        if not self.cell_features:
            raise RuntimeError("cell_features is empty")
        self.cell_dim = len(next(iter(self.cell_features.values())))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        d1 = row["drug1"]
        d2 = row["drug2"]
        cell_id = row["cell_line_id"]
        raw_y = float(row["synergy_loewe"])

        y = (raw_y - self.target_mean) / self.target_std

        fp1 = self.drug_features.get(d1, np.zeros(2048, dtype=np.float32))
        fp2 = self.drug_features.get(d2, np.zeros(2048, dtype=np.float32))
        cell_feat = self.cell_features.get(cell_id, np.zeros(self.cell_dim, dtype=np.float32))

        return {
            "drug1_features": torch.tensor(fp1, dtype=torch.float32),
            "drug2_features": torch.tensor(fp2, dtype=torch.float32),
            "context_features": torch.tensor(cell_feat, dtype=torch.float32),
            "label": torch.tensor(y, dtype=torch.float32),
            "raw_label": torch.tensor(raw_y, dtype=torch.float32),
        }


def collate_fn(batch):
    return {
        "drug1_features": torch.stack([b["drug1_features"] for b in batch]),
        "drug2_features": torch.stack([b["drug2_features"] for b in batch]),
        "context_features": torch.stack([b["context_features"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "raw_label": torch.stack([b["raw_label"] for b in batch]),
    }


def infer_split_mode(train_file: Path) -> str:
    return "cold_start" if "cold_start" in str(train_file).lower() else "random"


def make_inner_split_df(
    train_df: pd.DataFrame,
    mode: str,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = train_df.copy().reset_index(drop=True)
    df["drug1"] = df["drug1"].map(norm_drug)
    df["drug2"] = df["drug2"].map(norm_drug)

    rng = np.random.default_rng(seed)

    if mode == "random":
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_val = max(1, int(len(df) * val_ratio))
        val_idx = set(idx[:n_val].tolist())
        fit_mask = ~df.index.isin(val_idx)
        return df.loc[fit_mask].reset_index(drop=True), df.loc[~fit_mask].reset_index(drop=True)

    all_drugs = np.array(sorted(set(df["drug1"]) | set(df["drug2"])))
    rng.shuffle(all_drugs)
    n_val_drugs = max(1, int(len(all_drugs) * val_ratio))
    val_drugs = set(all_drugs[:n_val_drugs].tolist())
    fit_drugs = set(all_drugs[n_val_drugs:].tolist())

    fit_mask = df.apply(lambda r: (r["drug1"] in fit_drugs) and (r["drug2"] in fit_drugs), axis=1)
    fit_df = df.loc[fit_mask].reset_index(drop=True)
    val_df = df.loc[~fit_mask].reset_index(drop=True)

    if len(fit_df) == 0 or len(val_df) == 0:
        logger.warning("Cold-start inner split degenerated; fallback to random.")
        return make_inner_split_df(train_df, mode="random", val_ratio=val_ratio, seed=seed)

    return fit_df, val_df


def load_feature_assets(
    drug_feature_path: Path,
    cell_feature_path: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    with open(drug_feature_path, "rb") as f:
        raw_drug = pickle.load(f)
    with open(cell_feature_path, "rb") as f:
        raw_cell = pickle.load(f)

    if not isinstance(raw_drug, dict):
        raise ValueError(f"{drug_feature_path} is not a dict")
    if not isinstance(raw_cell, dict):
        raise ValueError(f"{cell_feature_path} is not a dict")

    drug_features = {}
    for k, v in raw_drug.items():
        nk = norm_drug(k)
        if not nk:
            continue
        try:
            arr = np.asarray(v, dtype=np.float32)
            if arr.ndim == 1:
                drug_features[nk] = arr
        except Exception:
            continue

    cell_features = {}
    for k, v in raw_cell.items():
        if isinstance(k, str) and k.startswith("__"):
            continue
        nk = norm_cell(k)
        if not nk:
            continue
        try:
            arr = np.asarray(v, dtype=np.float32)
            if arr.ndim == 1:
                cell_features[nk] = arr
        except Exception:
            continue

    if not drug_features:
        raise RuntimeError("drug_features is empty after normalization")
    if not cell_features:
        raise RuntimeError("cell_features is empty after normalization")

    return drug_features, cell_features


def build_model(model_config: Dict[str, Any], drug_dim: int, context_dim: int, device: torch.device):
    base_hidden = int(model_config.get("hidden_dim", 256))
    dropout_rate = float(model_config.get("dropout", 0.5))

    model = DeepSynergy(
        drug_channels=drug_dim,
        context_channels=context_dim,
        input_hidden_channels=base_hidden,
        middle_hidden_channels=max(1, base_hidden // 2),
        final_hidden_channels=max(1, base_hidden // 4),
        dropout_rate=dropout_rate,
    )
    return model.to(device)


@torch.no_grad()
def evaluate_regression(model, loader, device, target_mean, target_std):
    model.eval()
    preds, labels = [], []

    for batch in loader:
        drug1 = batch["drug1_features"].to(device)
        drug2 = batch["drug2_features"].to(device)
        cell = batch["context_features"].to(device)
        raw_y = batch["raw_label"]

        out = model(drug1, drug2, cell).squeeze(-1)
        pred = out.detach().cpu().numpy() * target_std + target_mean

        preds.append(pred)
        labels.append(raw_y.numpy())

    preds = np.concatenate(preds)
    labels = np.concatenate(labels)

    mse = mean_squared_error(labels, preds)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(labels, preds))
    pcc = float(pearsonr(labels, preds)[0]) if len(labels) > 1 else 0.0
    try:
        auc = float(roc_auc_score((labels > 0).astype(int), preds))
    except Exception:
        auc = 0.5

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MSE": float(mse),
        "PCC": pcc,
        "AUC": auc,
        "preds": preds,
        "labels": labels,
    }


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []

    for batch in tqdm(loader, desc="Training", leave=False):
        drug1 = batch["drug1_features"].to(device)
        drug2 = batch["drug2_features"].to(device)
        cell = batch["context_features"].to(device)
        label = batch["label"].to(device)

        pred = model(drug1, drug2, cell).squeeze(-1)
        loss = criterion(pred, label)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return float(np.mean(losses)) if losses else 0.0


def save_predictions_csv(labels: np.ndarray, preds: np.ndarray, path: Path):
    df = pd.DataFrame(
        {
            "y_true_reg": labels,
            "y_pred_reg": preds,
            "y_true_cls": (labels > 0).astype(int),
            "y_score_cls": preds,
        }
    )
    df.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description="Train DeepSynergy with inner/outer split discipline")
    parser.add_argument("--train_file", required=True, help="outer-train csv")
    parser.add_argument("--test_file", required=True, help="outer-test csv")
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--split_type", default=None, choices=["random", "cold_start", None], help="optional override")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--inner_val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--selection_metric", choices=["pcc", "rmse"], default="pcc")
    parser.add_argument("--early_stop_patience", type=int, default=10)

    parser.add_argument("--drug_feature_path", default="data/processed/drug_ecfp_fingerprints.pkl")
    parser.add_argument("--cell_feature_path", default="data/processed/cell_line_features.pkl")
    args = parser.parse_args()

    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = Path(args.train_file)
    test_path = Path(args.test_file)

    split_mode = args.split_type if args.split_type else infer_split_mode(train_path)

    outer_train_df = pd.read_csv(train_path)
    outer_test_df = pd.read_csv(test_path)
    fit_df, inner_val_df = make_inner_split_df(
        outer_train_df, mode=split_mode, val_ratio=args.inner_val_ratio, seed=args.seed
    )

    logger.info("Outer Train: %s", train_path)
    logger.info("Outer Test : %s", test_path)
    logger.info("Output     : %s", out_dir)
    logger.info("Split mode : %s", split_mode)
    logger.info("Seed       : %d", args.seed)
    logger.info(
        "Inner split generated | mode=%s | fit=%d | inner_val=%d | outer_test=%d",
        split_mode, len(fit_df), len(inner_val_df), len(outer_test_df)
    )

    drug_features, cell_features = load_feature_assets(
        Path(args.drug_feature_path),
        Path(args.cell_feature_path),
    )

    fit_ds = DrugCombDataset(fit_df, drug_features, cell_features, target_stats=None)
    inner_val_ds = DrugCombDataset(inner_val_df, drug_features, cell_features, target_stats=fit_ds.target_stats)
    outer_test_ds = DrugCombDataset(outer_test_df, drug_features, cell_features, target_stats=fit_ds.target_stats)

    pin_memory = str(args.device).startswith("cuda")
    fit_loader = DataLoader(
        fit_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=pin_memory
    )
    inner_val_loader = DataLoader(
        inner_val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=pin_memory
    )
    outer_test_loader = DataLoader(
        outer_test_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=pin_memory
    )

    drug_dim = len(next(iter(drug_features.values())))
    cell_dim = len(next(iter(cell_features.values())))
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model_config = {
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "drug_dim": drug_dim,
        "context_dim": cell_dim,
    }
    model = build_model(model_config, drug_dim, cell_dim, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    best_score = -np.inf if args.selection_metric == "pcc" else np.inf
    best_epoch = -1
    patience_counter = 0
    checkpoint_path = out_dir / "best_model.pt"

    ckpt_config = {
        "model_name": "deepsynergy_chemicalx",
        "split_mode": split_mode,
        "inner_val_ratio": args.inner_val_ratio,
        "drug_feature_path": str(Path(args.drug_feature_path)),
        "cell_feature_path": str(Path(args.cell_feature_path)),
        "selection_metric": args.selection_metric,
        "seed": args.seed,
        "model_config": model_config,
    }

    logger.info("Start training DeepSynergy...")
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, fit_loader, criterion, optimizer, device)
        inner_metrics = evaluate_regression(
            model, inner_val_loader, device,
            fit_ds.target_mean, fit_ds.target_std
        )

        logger.info(
            "Epoch %d: Train Loss=%.4f, Inner Val RMSE=%.4f, Inner Val PCC=%.4f, AUC=%.4f",
            epoch + 1, train_loss, inner_metrics["RMSE"], inner_metrics["PCC"], inner_metrics["AUC"]
        )

        current_score = inner_metrics["PCC"] if args.selection_metric == "pcc" else inner_metrics["RMSE"]
        improved = current_score > best_score if args.selection_metric == "pcc" else current_score < best_score

        if improved:
            best_score = current_score
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": ckpt_config,
                    "target_mean": fit_ds.target_mean,
                    "target_std": fit_ds.target_std,
                    "best_inner_metrics": {
                        "RMSE": float(inner_metrics["RMSE"]),
                        "MAE": float(inner_metrics["MAE"]),
                        "MSE": float(inner_metrics["MSE"]),
                        "PCC": float(inner_metrics["PCC"]),
                        "AUC": float(inner_metrics["AUC"]),
                    },
                    "best_epoch": best_epoch,
                },
                checkpoint_path,
            )
            logger.info("Best model saved at epoch %d", best_epoch)
        else:
            patience_counter += 1
            if patience_counter >= args.early_stop_patience:
                logger.info("Early stopping triggered at epoch %d", epoch + 1)
                break

    logger.info("Loaded checkpoint: %s", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    logger.info("Running final prediction on outer test set...")
    final_metrics = evaluate_regression(
        model, outer_test_loader, device,
        fit_ds.target_mean, fit_ds.target_std
    )

    metrics = {
        "RMSE": float(final_metrics["RMSE"]),
        "MAE": float(final_metrics["MAE"]),
        "MSE": float(final_metrics["MSE"]),
        "PCC": float(final_metrics["PCC"]),
        "AUC": float(final_metrics["AUC"]),
        "best_epoch": int(best_epoch),
        "best_inner_selection_score": float(best_score),
        "selection_metric": args.selection_metric,
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    save_predictions_csv(final_metrics["labels"], final_metrics["preds"], out_dir / "predictions.csv")
    logger.info("Results saved to %s", out_dir)


if __name__ == "__main__":
    main()
