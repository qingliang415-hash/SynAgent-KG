# src/baselines/prepare_data.py

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path
from typing import Dict, Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def norm_drug(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip().lower()


def norm_cell(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def generate_ecfp_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    if not smiles:
        return np.zeros(n_bits, dtype=np.float32)
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return np.zeros(n_bits, dtype=np.float32)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.asarray(fp, dtype=np.float32)
    except Exception as e:
        logger.warning("Failed to generate fingerprint for SMILES=%s, err=%s", str(smiles)[:80], e)
        return np.zeros(n_bits, dtype=np.float32)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def dump_pickle(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def build_ecfp_assets(
    drug_smiles_map_path: Path,
    output_path: Path,
    radius: int = 2,
    n_bits: int = 2048,
) -> Dict[str, np.ndarray]:
    raw = load_pickle(drug_smiles_map_path)
    if not isinstance(raw, dict):
        raise ValueError(f"{drug_smiles_map_path} is not a dict")

    fps = {}
    failed = 0
    for drug_name, smiles in raw.items():
        nd = norm_drug(drug_name)
        if not nd:
            continue
        fp = generate_ecfp_fingerprint(smiles, radius=radius, n_bits=n_bits)
        fps[nd] = fp
        if np.all(fp == 0):
            failed += 1

    dump_pickle(fps, output_path)
    logger.info("Saved ECFP fingerprints: %d drugs -> %s | failed_or_zero=%d", len(fps), output_path, failed)
    return fps


def build_scaled_cell_assets(
    cell_feature_path: Path,
    scaled_output_path: Path,
    scaler_output_path: Path,
) -> Dict[str, np.ndarray]:
    raw = load_pickle(cell_feature_path)
    if not isinstance(raw, dict):
        raise ValueError(f"{cell_feature_path} is not a dict")

    cleaned = {}
    ref_dim = None

    for k, v in raw.items():
        if isinstance(k, str) and k.startswith("__"):
            continue
        nk = norm_cell(k)
        if not nk:
            continue
        try:
            arr = np.asarray(v, dtype=np.float32)
        except Exception:
            continue
        if arr.ndim != 1:
            continue
        if ref_dim is None:
            ref_dim = arr.shape[0]
        if arr.shape[0] != ref_dim:
            logger.warning("Skip cell %s due to inconsistent dim=%d (ref=%d)", nk, arr.shape[0], ref_dim)
            continue
        cleaned[nk] = arr

    if not cleaned:
        raise RuntimeError(f"No valid cell features found in {cell_feature_path}")

    matrix = np.stack(list(cleaned.values()), axis=0)
    scaler = StandardScaler()
    matrix_scaled = scaler.fit_transform(matrix)

    scaled = {
        cell_id: matrix_scaled[i].astype(np.float32)
        for i, cell_id in enumerate(cleaned.keys())
    }

    dump_pickle(scaled, scaled_output_path)
    dump_pickle(scaler, scaler_output_path)

    logger.info(
        "Saved scaled cell features: %d cells x %d dims -> %s",
        len(scaled), matrix_scaled.shape[1], scaled_output_path
    )
    logger.info("Saved scaler -> %s", scaler_output_path)
    return scaled


def main():
    parser = argparse.ArgumentParser(description="Prepare DeepSynergy baseline assets")
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--drug_smiles_map", default=None, help="default: <data_dir>/drug_smiles_map.pkl")
    parser.add_argument("--cell_feature_path", default=None, help="default: <data_dir>/cell_line_features.pkl")
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n_bits", type=int, default=2048)
    parser.add_argument("--skip_ecfp", action="store_true")
    parser.add_argument("--write_scaled_cell_features", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    drug_smiles_map_path = Path(args.drug_smiles_map) if args.drug_smiles_map else data_dir / "drug_smiles_map.pkl"
    cell_feature_path = Path(args.cell_feature_path) if args.cell_feature_path else data_dir / "cell_line_features.pkl"

    logger.info("=" * 60)
    logger.info("Preparing DeepSynergy baseline assets")
    logger.info("data_dir=%s", data_dir)
    logger.info("drug_smiles_map=%s", drug_smiles_map_path)
    logger.info("cell_feature_path=%s", cell_feature_path)
    logger.info("=" * 60)

    if not args.skip_ecfp:
        build_ecfp_assets(
            drug_smiles_map_path=drug_smiles_map_path,
            output_path=data_dir / "drug_ecfp_fingerprints.pkl",
            radius=args.radius,
            n_bits=args.n_bits,
        )

    if args.write_scaled_cell_features:
        build_scaled_cell_assets(
            cell_feature_path=cell_feature_path,
            scaled_output_path=data_dir / "cell_line_features_scaled.pkl",
            scaler_output_path=data_dir / "cell_line_scaler.pkl",
        )

    logger.info("Done.")


if __name__ == "__main__":
    main()
