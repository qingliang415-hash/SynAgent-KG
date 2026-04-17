# src/baselines/evaluate_chemicalx.py
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader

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

from src.baselines.train_chemicalx import (
    DrugCombDataset,
    collate_fn,
    build_model,
    load_feature_assets,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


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
    parser = argparse.ArgumentParser(description="Evaluate DeepSynergy checkpoint on outer test")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_file", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    output_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Checkpoint: %s", ckpt_path)
    logger.info("Test file : %s", args.test_file)
    logger.info("Output dir: %s", output_dir)
    logger.info("Device    : %s", device)

    checkpoint = torch.load(ckpt_path, map_location=device)
    config = checkpoint["config"]
    model_config = config["model_config"]

    drug_feature_path = Path(config["drug_feature_path"])
    cell_feature_path = Path(config["cell_feature_path"])
    drug_features, cell_features = load_feature_assets(drug_feature_path, cell_feature_path)

    test_df = pd.read_csv(args.test_file)
    target_stats = {
        "mean": float(checkpoint["target_mean"]),
        "std": float(checkpoint["target_std"]),
    }
    test_ds = DrugCombDataset(test_df, drug_features, cell_features, target_stats=target_stats)

    pin_memory = device.type == "cuda"
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(model_config, model_config["drug_dim"], model_config["context_dim"], device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = evaluate_regression(
        model,
        test_loader,
        device,
        target_stats["mean"],
        target_stats["std"],
    )

    metrics_out = {
        "RMSE": float(metrics["RMSE"]),
        "MAE": float(metrics["MAE"]),
        "MSE": float(metrics["MSE"]),
        "PCC": float(metrics["PCC"]),
        "AUC": float(metrics["AUC"]),
    }

    with open(output_dir / "metrics_eval.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=4, ensure_ascii=False)

    save_predictions_csv(metrics["labels"], metrics["preds"], output_dir / "predictions_eval.csv")
    logger.info("Evaluation saved to %s", output_dir)


if __name__ == "__main__":
    main()
