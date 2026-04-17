import logging
import pickle
from pathlib import Path
from typing import Dict, Optional, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.features.structural_features import smiles_to_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DrugCombDataset(Dataset):

    def __init__(
        self,
        data_path: Path,
        smiles_map_path: Path,
        semantic_emb_path: Path,
        cell_feature_path: Optional[Path] = None,
        target_stats: Optional[Dict[str, float]] = None,
        drug_targets_path: str = "data/processed/drug_targets.pkl",
        motif_ids_path: str = "data/processed/drug_motif_ids.pkl",
        motif_vocab_path: str = "data/processed/motif_vocab.pkl",
        cell_line_to_id: Optional[Dict[str, int]] = None,
        classification_threshold: float = 0.0,
    ):
        self.data_path = Path(data_path)
        self.classification_threshold = float(classification_threshold)

        self.df = pd.read_csv(self.data_path)
        logger.info("加载数据集: %d 条记录", len(self.df))


        required_cols = ["drug1", "drug2", "synergy_loewe"]
        missing_cols = [c for c in required_cols if c not in self.df.columns]
        if missing_cols:
            raise ValueError(f"数据文件缺少必要列: {missing_cols} | file={self.data_path}")


        self.df["drug1"] = self.df["drug1"].map(self._norm_drug_name)
        self.df["drug2"] = self.df["drug2"].map(self._norm_drug_name)
        if "cell_line_id" in self.df.columns:
            self.df["cell_line_id"] = self.df["cell_line_id"].map(self._norm_cell_id)
        else:

            self.df["cell_line_id"] = ""


        self.df["synergy_loewe"] = pd.to_numeric(self.df["synergy_loewe"], errors="coerce")
        self.df = self.df.dropna(subset=["synergy_loewe"]).reset_index(drop=True)


        if target_stats is None:
            self.target_mean = float(self.df["synergy_loewe"].mean())
            self.target_std = float(self.df["synergy_loewe"].std())
        else:
            self.target_mean = float(target_stats["mean"])
            self.target_std = float(target_stats["std"])

        if (not np.isfinite(self.target_std)) or self.target_std < 1e-8:
            logger.warning("target_std 非法或过小，已回退为 1.0")
            self.target_std = 1.0

        self.target_stats = {"mean": self.target_mean, "std": self.target_std}


        self.cell_line_expression_map: Dict[str, np.ndarray] = {}
        self.cell_line_to_id: Dict[str, int] = {}
        self.num_cell_lines: int = 1
        self.use_expression: bool = False
        self.num_genes: int = 0

        if cell_feature_path is not None and Path(cell_feature_path).exists():
            with open(cell_feature_path, "rb") as f:
                raw_cell_features = pickle.load(f)


            cleaned_cell_features: Dict[str, np.ndarray] = {}
            for k, v in raw_cell_features.items():
                if isinstance(k, str) and k.startswith("__"):
                    continue
                try:
                    arr = np.asarray(v, dtype=np.float32)
                    if arr.ndim == 1:
                        cleaned_cell_features[self._norm_cell_id(k)] = arr
                except Exception:
                    continue


            if cell_line_to_id is None:
                unique_cells = sorted(self.df["cell_line_id"].astype(str).unique())

                self.cell_line_to_id = {cid: idx + 1 for idx, cid in enumerate(unique_cells)}
            else:

                self.cell_line_to_id = dict(cell_line_to_id)

            self.num_cell_lines = max(self.cell_line_to_id.values(), default=0) + 1


            unique_cells_in_df = set(self.df["cell_line_id"].astype(str).unique())
            for cid in unique_cells_in_df:
                if cid in cleaned_cell_features:
                    self.cell_line_expression_map[cid] = cleaned_cell_features[cid]

            if self.cell_line_expression_map:
                self.use_expression = True
                self.num_genes = int(next(iter(self.cell_line_expression_map.values())).shape[0])


        self.drug_smiles_map: Dict[str, str] = {}
        if Path(smiles_map_path).exists():
            with open(smiles_map_path, "rb") as f:
                raw_smiles_map = pickle.load(f)

            for k, v in raw_smiles_map.items():
                nk = self._norm_drug_name(k)
                if nk:
                    self.drug_smiles_map[nk] = v


        self.semantic_embeddings: Dict[str, np.ndarray] = {}
        if Path(semantic_emb_path).exists():
            with open(semantic_emb_path, "rb") as f:
                raw_semantic_embeddings = pickle.load(f)

            temp_sem = {}
            for k, v in raw_semantic_embeddings.items():
                nk = self._norm_drug_name(k)
                if not nk:
                    continue
                try:
                    temp_sem[nk] = np.asarray(v, dtype=np.float32)
                except Exception:
                    continue

            if temp_sem:

                keys = list(temp_sem.keys())
                all_vecs = np.asarray([temp_sem[k] for k in keys], dtype=np.float32)

                mean_vec = all_vecs.mean(axis=0, keepdims=True)
                centered = all_vecs - mean_vec
                norms = np.linalg.norm(centered, axis=1, keepdims=True) + 1e-8
                normalized = centered / norms

                self.semantic_embeddings = {
                    k: normalized[i].astype(np.float32)
                    for i, k in enumerate(keys)
                }

        self.embedding_dim = (
            len(next(iter(self.semantic_embeddings.values())))
            if self.semantic_embeddings
            else 768
        )


        self.drug_targets_map: Dict[str, list] = {}
        self.target_to_id: Dict[str, int] = {}
        self.num_total_targets: int = 0
        self.max_targets: int = 61

        target_map_path = Path(drug_targets_path)
        if target_map_path.exists():
            with open(target_map_path, "rb") as f:
                target_data = pickle.load(f)

            raw_mapping = target_data.get("mapping", {})
            self.target_to_id = target_data.get("target_to_id", {})
            self.num_total_targets = len(self.target_to_id)


            for drug_name, targets in raw_mapping.items():
                nd = self._norm_drug_name(drug_name)
                if nd:
                    self.drug_targets_map[nd] = targets


        self.drug_motif_map: Dict[str, list] = {}
        self.num_motifs: int = 0
        self.max_motifs: int = 32

        motif_path = Path(motif_ids_path)
        vocab_path = Path(motif_vocab_path)
        if motif_path.exists() and vocab_path.exists():
            with open(motif_path, "rb") as f:
                raw_motif_map = pickle.load(f)
            with open(vocab_path, "rb") as f:
                vocab = pickle.load(f)

            for drug_name, motif_ids in raw_motif_map.items():
                nd = self._norm_drug_name(drug_name)
                if nd:
                    self.drug_motif_map[nd] = motif_ids

            self.num_motifs = len(vocab) + 1

    @staticmethod
    def _norm_cell_id(x: Any) -> str:
        if pd.isna(x):
            return ""
        return str(x).strip()

    @staticmethod
    def _norm_drug_name(x: Any) -> str:
        if pd.isna(x):
            return ""
        return str(x).strip()

    def __len__(self) -> int:
        return len(self.df)

    def _get_target_ids(self, drug_name: str) -> torch.Tensor:
        drug_name = self._norm_drug_name(drug_name)
        t_ids = [
            self.target_to_id[t]
            for t in self.drug_targets_map.get(drug_name, [])
            if t in self.target_to_id
        ]
        if len(t_ids) < self.max_targets:
            t_ids = t_ids + [0] * (self.max_targets - len(t_ids))
        else:
            t_ids = t_ids[:self.max_targets]
        return torch.tensor(t_ids, dtype=torch.long)

    def _get_motif_ids(self, drug_name: str) -> torch.Tensor:
        drug_name = self._norm_drug_name(drug_name)
        m_ids = self.drug_motif_map.get(drug_name, [])
        if len(m_ids) < self.max_motifs:
            m_ids = m_ids + [0] * (self.max_motifs - len(m_ids))
        else:
            m_ids = m_ids[:self.max_motifs]
        return torch.tensor(m_ids, dtype=torch.long)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]

        drug1 = self._norm_drug_name(row["drug1"])
        drug2 = self._norm_drug_name(row["drug2"])
        cell_id = self._norm_cell_id(row["cell_line_id"])


        raw_score = float(row["synergy_loewe"])
        scaled_score = (raw_score - self.target_mean) / self.target_std

        synergy_score = torch.tensor(scaled_score, dtype=torch.float32)
        synergy_label = torch.tensor(
            1.0 if raw_score >= self.classification_threshold else 0.0,
            dtype=torch.float32,
        )


        graph1 = smiles_to_graph(self.drug_smiles_map.get(drug1, ""))
        graph2 = smiles_to_graph(self.drug_smiles_map.get(drug2, ""))
        has_structure = (graph1 is not None) and (graph2 is not None)


        sem_emb1 = torch.tensor(
            self.semantic_embeddings.get(drug1, np.zeros(self.embedding_dim, dtype=np.float32)),
            dtype=torch.float32,
        )
        sem_emb2 = torch.tensor(
            self.semantic_embeddings.get(drug2, np.zeros(self.embedding_dim, dtype=np.float32)),
            dtype=torch.float32,
        )


        target_ids1 = self._get_target_ids(drug1)
        target_ids2 = self._get_target_ids(drug2)

        # ===== Motif =====
        motif_ids1 = self._get_motif_ids(drug1)
        motif_ids2 = self._get_motif_ids(drug2)


        cell_line_idx = self.cell_line_to_id.get(cell_id, 0)

        expression_vector = None
        if self.use_expression and cell_id in self.cell_line_expression_map:
            expression_vector = torch.tensor(
                self.cell_line_expression_map[cell_id],
                dtype=torch.float32,
            )

        return {
            "graph1": graph1,
            "graph2": graph2,
            "sem_emb1": sem_emb1,
            "sem_emb2": sem_emb2,
            "target_ids1": target_ids1,
            "target_ids2": target_ids2,
            "motif_ids1": motif_ids1,
            "motif_ids2": motif_ids2,
            "has_structure": has_structure,
            "cell_line_id": torch.tensor(cell_line_idx, dtype=torch.long),
            "cell_line_expression": expression_vector,
            "synergy_score": synergy_score,
            "synergy_label": synergy_label,
        }


def collate_fn(batch: list) -> Dict[str, Any]:
    from torch_geometric.data import Batch

    g1_list = []
    g2_list = []
    has_structure_list = []

    for item in batch:
        if item["graph1"] is not None and item["graph2"] is not None:
            g1_list.append(item["graph1"])
            g2_list.append(item["graph2"])
            has_structure_list.append(1.0)
        else:
            has_structure_list.append(0.0)

    res = {
        "sem_emb1": torch.stack([item["sem_emb1"] for item in batch]),
        "sem_emb2": torch.stack([item["sem_emb2"] for item in batch]),
        "target_ids1": torch.stack([item["target_ids1"] for item in batch]),
        "target_ids2": torch.stack([item["target_ids2"] for item in batch]),
        "motif_ids1": torch.stack([item["motif_ids1"] for item in batch]),
        "motif_ids2": torch.stack([item["motif_ids2"] for item in batch]),
        "cell_line_id": torch.stack([item["cell_line_id"] for item in batch]),
        "synergy_score": torch.stack([item["synergy_score"] for item in batch]),
        "synergy_label": torch.stack([item["synergy_label"] for item in batch]),
        "has_structure": torch.tensor(has_structure_list, dtype=torch.float32),
    }

    res["graph1"] = Batch.from_data_list(g1_list) if g1_list else None
    res["graph2"] = Batch.from_data_list(g2_list) if g2_list else None


    exprs = [item["cell_line_expression"] for item in batch]
    num_genes = next((e.shape[0] for e in exprs if e is not None), None)
    if num_genes is not None:
        res["cell_line_expression"] = torch.stack(
            [
                e if e is not None else torch.zeros(num_genes, dtype=torch.float32)
                for e in exprs
            ]
        )
    else:
        res["cell_line_expression"] = None

    return res