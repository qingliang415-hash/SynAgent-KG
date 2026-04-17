from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from src.baselines.deepdds_core import DeepDDS_PyG, smiles_to_pyg_graph
from src.baselines.train_deepdds_pyg import CustomDeepDDSDataset, custom_collate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_data", required=True)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    data_dir = Path("data/processed")
    with open(data_dir / "drug_smiles_map.pkl", "rb") as f:
        smiles_map = pickle.load(f)

    cfg = checkpoint["config"]
    cell_feature_path = Path(cfg["cell_feature_path"])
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

    graph_map = {str(k).strip(): smiles_to_pyg_graph(v) for k, v in smiles_map.items()}
    test_df = pd.read_csv(args.test_data)

    ds = CustomDeepDDSDataset(
        test_df,
        graph_map,
        cell_features,
        target_stats={"mean": checkpoint["mean"], "std": checkpoint["std"]},
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate)

    sample_mol = next(iter(graph_map.values()))
    model = DeepDDS_PyG(
        atom_feature_dim=sample_mol.x.shape[1],
        cell_line_dim=len(next(iter(cell_features.values()))),
        gnn_hidden_dim=int(cfg["gnn_hidden_dim"]),
        gnn_num_layers=int(cfg["gnn_num_layers"]),
        cell_mlp_dim=int(cfg["context_output_channels"]),
        fc_hidden_dims=list(cfg["head_hidden_channels"]),
        dropout=float(cfg["dropout_rate"]),
        heads=int(cfg.get("heads", 4)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    preds, labels = [], []
    with torch.no_grad():
        for mol1, mol2, cell, _, raw_y in loader:
            mol1 = mol1.to(device)
            mol2 = mol2.to(device)
            cell = cell.to(device)
            out = model(
                mol1.x, mol1.edge_index, mol1.edge_attr, mol1.batch,
                mol2.x, mol2.edge_index, mol2.edge_attr, mol2.batch,
                cell,
            ).squeeze()
            pred = out.cpu().numpy() * ds.target_std + ds.target_mean
            preds.append(pred)
            labels.append(raw_y.numpy())

    preds = np.concatenate(preds)
    labels = np.concatenate(labels)

    mse = mean_squared_error(labels, preds)
    mae = mean_absolute_error(labels, preds)
    rmse = float(np.sqrt(mse))
    pcc, p_value = pearsonr(labels, preds) if len(labels) > 1 else (0.0, 1.0)

    binary_preds = (preds > 0).astype(int)
    binary_labels = (labels > 0).astype(int)
    try:
        auc = float(roc_auc_score(binary_labels, preds))
    except Exception:
        auc = 0.5

    metrics = {
        "PCC": float(pcc),
        "PCC_p_value": float(p_value),
        "RMSE": rmse,
        "MAE": float(mae),
        "MSE": float(mse),
        "AUC": auc,
        "Accuracy": float(accuracy_score(binary_labels, binary_preds)),
        "F1": float(f1_score(binary_labels, binary_preds, zero_division=0)),
        "Precision": float(precision_score(binary_labels, binary_preds, zero_division=0)),
        "Recall": float(recall_score(binary_labels, binary_preds, zero_division=0)),
    }

    output_dir = Path(args.checkpoint).parent
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    pd.DataFrame({"y_true": labels, "y_pred": preds}).to_csv(output_dir / "predictions.csv", index=False)

    print(json.dumps(metrics, indent=4, ensure_ascii=False))
    print(f"[Success] Metrics saved to: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
