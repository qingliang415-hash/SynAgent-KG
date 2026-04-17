from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.baselines.deepdds_core import DeepDDS_PyG, batch_graphs, smiles_to_pyg_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CustomDeepDDSDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        graph_map: Dict[str, object],
        cell_features: Dict[str, np.ndarray],
        target_stats: Optional[Dict[str, float]] = None,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.graph_map = graph_map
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
        self.cell_dim = len(next(iter(self.cell_features.values())))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        d1 = str(row["drug1"]).strip()
        d2 = str(row["drug2"]).strip()
        cell_id = str(row["cell_line_id"]).strip()

        mol1 = self.graph_map.get(d1)
        mol2 = self.graph_map.get(d2)
        if mol1 is None:
            mol1 = smiles_to_pyg_graph("C")
        if mol2 is None:
            mol2 = smiles_to_pyg_graph("C")

        cell_feat = self.cell_features.get(cell_id)
        if cell_feat is None:
            cell_feat = np.zeros(self.cell_dim, dtype=np.float32)

        raw_y = float(row["synergy_loewe"])
        y = (raw_y - self.target_mean) / self.target_std

        return (
            mol1,
            mol2,
            np.asarray(cell_feat, dtype=np.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(raw_y, dtype=torch.float32),
        )


def custom_collate(batch):
    mol1_list, mol2_list, cell_list, y_list, raw_y_list = zip(*batch)
    return (
        batch_graphs(list(mol1_list)),
        batch_graphs(list(mol2_list)),
        torch.tensor(np.stack(cell_list), dtype=torch.float32),
        torch.stack(list(y_list)),
        torch.stack(list(raw_y_list)),
    )


def infer_split_mode(train_file: Path) -> str:
    """
    Robust split-mode inference.

    Important:
    The project uses unified filenames like:
        train_cold_start.csv / test_cold_start.csv
    even inside random-fold directories, so matching the filename itself will
    incorrectly classify random folds as cold_start.

    Therefore infer from directory parts instead of basename.
    """
    parts = [p.lower() for p in train_file.parts]

    if "random" in parts:
        return "random"
    if "cold_start" in parts:
        return "cold_start"

    return "random"


def make_inner_split_df(
    train_df: pd.DataFrame,
    mode: str,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = train_df.copy().reset_index(drop=True)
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
        logger.warning("Cold-start inner split degenerated; fallback to random inner split.")
        return make_inner_split_df(train_df, mode="random", val_ratio=val_ratio, seed=seed)

    return fit_df, val_df


@torch.no_grad()
def evaluate_regression(model, loader, device, target_mean, target_std):
    model.eval()
    preds, labels = [], []

    for mol1, mol2, cell, _, raw_y in loader:
        mol1 = mol1.to(device)
        mol2 = mol2.to(device)
        cell = cell.to(device)

        out = model(
            mol1.x, mol1.edge_index, mol1.edge_attr, mol1.batch,
            mol2.x, mol2.edge_index, mol2.edge_attr, mol2.batch,
            cell,
        ).squeeze()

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


def train_deepdds(
    fold_id: int,
    train_file: str,
    test_file: str,
    output_dir: str,
    split_type: Optional[str] = None,
    device: str = "cuda",
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    inner_val_ratio: float = 0.1,
    num_workers: int = 4,
    seed: int = 42,
):
    set_seed(seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = Path(train_file)
    test_path = Path(test_file)

    if split_type is not None:
        split_mode = split_type.strip().lower()
        if split_mode not in {"random", "cold_start"}:
            raise ValueError(f"Unsupported split_type: {split_type}")
    else:
        split_mode = infer_split_mode(train_path)

    outer_train_df = pd.read_csv(train_path)
    outer_test_df = pd.read_csv(test_path)
    fit_df, inner_val_df = make_inner_split_df(outer_train_df, split_mode, inner_val_ratio, seed)

    logger.info(
        "Fold %s | mode=%s | fit=%d | inner_val=%d | outer_test=%d",
        fold_id, split_mode, len(fit_df), len(inner_val_df), len(outer_test_df)
    )

    data_dir = Path("data/processed")
    with open(data_dir / "drug_smiles_map.pkl", "rb") as f:
        smiles_map = pickle.load(f)

    cell_feature_candidates = [
        data_dir / "cell_line_features.pkl",
    ]
    cell_feature_path = next((p for p in cell_feature_candidates if p.exists()), None)
    if cell_feature_path is None:
        raise FileNotFoundError("No cell line feature file found.")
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
        raise RuntimeError("Cell feature file is empty after filtering metadata keys.")

    logger.info("Building molecular graphs...")
    all_drugs = set(outer_train_df["drug1"]) | set(outer_train_df["drug2"]) | set(outer_test_df["drug1"]) | set(outer_test_df["drug2"])
    graph_map = {}
    for drug in tqdm(sorted(all_drugs), leave=False):
        if drug in smiles_map:
            graph_map[str(drug).strip()] = smiles_to_pyg_graph(smiles_map[drug])

    fit_ds = CustomDeepDDSDataset(fit_df, graph_map, cell_features, target_stats=None)
    inner_val_ds = CustomDeepDDSDataset(inner_val_df, graph_map, cell_features, target_stats=fit_ds.target_stats)
    outer_test_ds = CustomDeepDDSDataset(outer_test_df, graph_map, cell_features, target_stats=fit_ds.target_stats)

    fit_loader = DataLoader(fit_ds, batch_size=batch_size, shuffle=True, collate_fn=custom_collate, num_workers=num_workers)
    inner_val_loader = DataLoader(inner_val_ds, batch_size=batch_size, shuffle=False, collate_fn=custom_collate, num_workers=num_workers)
    outer_test_loader = DataLoader(outer_test_ds, batch_size=batch_size, shuffle=False, collate_fn=custom_collate, num_workers=num_workers)

    sample_mol = next(iter(graph_map.values()))
    atom_dim = sample_mol.x.shape[1]
    cell_dim = len(next(iter(cell_features.values())))

    model = DeepDDS_PyG(
        atom_feature_dim=atom_dim,
        cell_line_dim=cell_dim,
        gnn_hidden_dim=256,
        gnn_num_layers=3,
        cell_mlp_dim=256,
        fc_hidden_dims=[1024, 512, 128],
        dropout=0.2,
        heads=4,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    best_inner_pcc = -1.0
    best_epoch = -1
    checkpoint_path = out_dir / "best_model.pt"

    ckpt_config = {
        "gnn_hidden_dim": 256,
        "gnn_num_layers": 3,
        "context_output_channels": 256,
        "head_hidden_channels": [1024, 512, 128],
        "dropout_rate": 0.2,
        "heads": 4,
        "cell_feature_path": str(cell_feature_path),
        "split_mode": split_mode,
        "inner_val_ratio": inner_val_ratio,
    }

    logger.info("Start training DeepDDS fold %s", fold_id)
    for epoch in range(epochs):
        model.train()
        losses = []

        for mol1, mol2, cell, label, _ in tqdm(fit_loader, desc=f"Fold {fold_id} Epoch {epoch+1}", leave=False):
            mol1 = mol1.to(device)
            mol2 = mol2.to(device)
            cell = cell.to(device)
            label = label.to(device)

            pred = model(
                mol1.x, mol1.edge_index, mol1.edge_attr, mol1.batch,
                mol2.x, mol2.edge_index, mol2.edge_attr, mol2.batch,
                cell,
            ).squeeze()
            loss = criterion(pred, label)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        inner_metrics = evaluate_regression(
            model, inner_val_loader, device,
            fit_ds.target_mean, fit_ds.target_std
        )
        logger.info(
            "Epoch %d: Train Loss=%.4f, Inner Val RMSE=%.4f, Inner Val PCC=%.4f",
            epoch + 1,
            float(np.mean(losses)) if losses else 0.0,
            inner_metrics["RMSE"],
            inner_metrics["PCC"],
        )

        if inner_metrics["PCC"] > best_inner_pcc:
            best_inner_pcc = inner_metrics["PCC"]
            best_epoch = epoch + 1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": ckpt_config,
                    "mean": fit_ds.target_mean,
                    "std": fit_ds.target_std,
                    "best_inner_pcc": best_inner_pcc,
                    "best_epoch": best_epoch,
                    "fold": fold_id,
                },
                checkpoint_path,
            )
            logger.info("Best model saved at epoch %d (Inner Val PCC=%.4f)", best_epoch, best_inner_pcc)

    logger.info("Running final evaluation on OUTER TEST...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_metrics = evaluate_regression(
        model, outer_test_loader, device,
        fit_ds.target_mean, fit_ds.target_std
    )

    metrics = {
        "RMSE": final_metrics["RMSE"],
        "MAE": final_metrics["MAE"],
        "MSE": final_metrics["MSE"],
        "PCC": final_metrics["PCC"],
        "AUC": final_metrics["AUC"],
        "best_inner_pcc": float(best_inner_pcc),
        "best_epoch": int(best_epoch),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    pd.DataFrame({
        "y_true": final_metrics["labels"],
        "y_pred": final_metrics["preds"],
        "y_true_cls": (final_metrics["labels"] > 0).astype(int),
    }).to_csv(out_dir / "predictions.csv", index=False)

    logger.info("Saved metrics and predictions to %s", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--test_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split_type", choices=["random", "cold_start"], default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--inner_val_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    train_deepdds(
        fold_id=args.fold,
        train_file=args.train_file,
        test_file=args.test_file,
        output_dir=args.output_dir,
        split_type=args.split_type,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        inner_val_ratio=args.inner_val_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )
