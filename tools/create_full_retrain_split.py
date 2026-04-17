#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate a full-data retrain split for final SynAgent-KG training.

Outputs:
data/processed/final_retrain/<mode>/
  - train_cold_start.csv   fit/train portion used by train.py
  - test_cold_start.csv    inner validation portion used by train.py
  - full_retrain_all.csv   all cleaned internal data
  - split_meta.json

Design:
- random mode:
    random row-level split into fit/train and validation
- cold_start mode:
    choose a validation drug set; training rows require both drugs in
    fit_drugs, while validation rows contain at least one unseen drug

This is intended for final model retraining after cross-validation has
frozen the architecture and hyperparameters.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_COLS = ["drug1", "drug2", "cell_line_id", "synergy_loewe"]


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = df.dropna(subset=REQUIRED_COLS).copy()
    out = out.reset_index(drop=True)
    return out


def random_split(df: pd.DataFrame, val_ratio: float, seed: int) -> Tuple[pd.Index, pd.Index, Dict]:
    rng = np.random.RandomState(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(df) * val_ratio)))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    meta = {
        "mode": "random",
        "seed": seed,
        "val_ratio": val_ratio,
        "n_total": int(len(df)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
    }
    return pd.Index(train_idx), pd.Index(val_idx), meta


def cold_start_split(
    df: pd.DataFrame,
    val_ratio: float,
    seed: int,
    max_tries: int = 200,
) -> Tuple[pd.Index, pd.Index, Dict]:
    all_drugs = np.array(sorted(set(df["drug1"]) | set(df["drug2"])))
    if len(all_drugs) < 10:
        raise ValueError("Too few unique drugs for a meaningful cold-start validation split.")

    n_val_drugs = max(1, int(round(len(all_drugs) * val_ratio)))
    rng = np.random.RandomState(seed)

    best = None
    best_score = None

    for _ in range(max_tries):
        perm = rng.permutation(len(all_drugs))
        val_drugs = set(all_drugs[perm[:n_val_drugs]])
        fit_drugs = set(all_drugs[perm[n_val_drugs:]])

        train_mask = df["drug1"].isin(fit_drugs) & df["drug2"].isin(fit_drugs)
        val_mask = ~train_mask

        n_train = int(train_mask.sum())
        n_val = int(val_mask.sum())

        score = abs((n_val / len(df)) - val_ratio)
        if best is None or score < best_score:
            best = (train_mask, val_mask, fit_drugs, val_drugs)
            best_score = score

        if n_train > 0 and n_val > 0 and n_train >= int(0.55 * len(df)) and n_val >= int(0.05 * len(df)):
            train_idx = df.index[train_mask]
            val_idx = df.index[val_mask]
            meta = {
                "mode": "cold_start",
                "seed": seed,
                "val_ratio_drugs": val_ratio,
                "n_total": int(len(df)),
                "n_unique_drugs": int(len(all_drugs)),
                "n_fit_drugs": int(len(fit_drugs)),
                "n_val_drugs": int(len(val_drugs)),
                "n_train_rows": int(len(train_idx)),
                "n_val_rows": int(len(val_idx)),
                "note": "validation rows contain at least one unseen drug relative to fit/train rows",
            }
            return pd.Index(train_idx), pd.Index(val_idx), meta

    train_mask, val_mask, fit_drugs, val_drugs = best
    train_idx = df.index[train_mask]
    val_idx = df.index[val_mask]
    meta = {
        "mode": "cold_start",
        "seed": seed,
        "val_ratio_drugs": val_ratio,
        "n_total": int(len(df)),
        "n_unique_drugs": int(len(all_drugs)),
        "n_fit_drugs": int(len(fit_drugs)),
        "n_val_drugs": int(len(val_drugs)),
        "n_train_rows": int(len(train_idx)),
        "n_val_rows": int(len(val_idx)),
        "note": "best-effort split chosen after max_tries",
    }
    return pd.Index(train_idx), pd.Index(val_idx), meta


def main():
    parser = argparse.ArgumentParser(description="Create a full-data retrain split for final SynAgent-KG training")
    parser.add_argument("--source_file", type=str, default="data/processed/synergy_data_clean.csv")
    parser.add_argument("--output_root", type=str, default="data/processed/final_retrain")
    parser.add_argument("--mode", type=str, default="cold_start", choices=["random", "cold_start"])
    parser.add_argument("--val_ratio", type=float, default=0.1, help="row ratio for random; drug ratio for cold_start")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean_old", action="store_true", help="remove existing output directory before writing")
    args = parser.parse_args()

    source_path = Path(args.source_file)
    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    df = pd.read_csv(source_path)
    df = clean_dataframe(df)
    logger.info("Loaded %d cleaned rows from %s", len(df), source_path)

    out_dir = Path(args.output_root) / args.mode
    if out_dir.exists() and args.clean_old:
        logger.warning("Removing existing directory: %s", out_dir)
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "random":
        train_idx, val_idx, meta = random_split(df, val_ratio=args.val_ratio, seed=args.seed)
    else:
        train_idx, val_idx, meta = cold_start_split(df, val_ratio=args.val_ratio, seed=args.seed)

    train_df = df.loc[train_idx].reset_index(drop=True)
    val_df = df.loc[val_idx].reset_index(drop=True)

    # Keep filenames compatible with current train.py conventions.
    train_path = out_dir / "train_cold_start.csv"
    val_path = out_dir / "test_cold_start.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    df.to_csv(out_dir / "full_retrain_all.csv", index=False)

    with open(out_dir / "split_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    logger.info("Saved train split: %s (%d rows)", train_path, len(train_df))
    logger.info("Saved validation split: %s (%d rows)", val_path, len(val_df))
    logger.info("Saved all-data snapshot: %s (%d rows)", out_dir / "full_retrain_all.csv", len(df))
    logger.info("Saved metadata: %s", out_dir / "split_meta.json")


if __name__ == "__main__":
    main()
