from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.data import Batch

from src.features.structural_features import get_edge_dim, get_node_dim, smiles_to_graph
from src.models.synagent_kg import SynAgentKGSynergy

from .config import AppConfig
from .evidence_store import LiteratureEvidenceStore
from .llm_client import LLMClient
from .prompts import build_llm_payload_for_prompt, build_system_prompt, build_user_prompt
from .schemas import (
    ExplanationPayload,
    PredictionCoreOutput,
    PredictionRequest,
    PredictionResponse,
    StructuredEvidence,
)

# ============================================================
# Drug-specific explanation priority
# NOTE:
# - This is ONLY used for explanation-layer target compression.
# - It does NOT alter model inference.
# ============================================================
DRUG_EXPLANATION_PRIORITY: Dict[str, List[str]] = {
    "CRIZOTINIB": ["ALK", "MET", "ROS1", "RET", "AXL", "IGF1R"],
    "SUNITINIB": ["KDR", "FLT1", "FLT3", "FLT4", "PDGFRA", "PDGFRB", "KIT", "FGFR1", "FGFR2", "FGFR3", "FGFR4", "MET"],
    "AXITINIB": ["KDR", "FLT1", "FLT4", "PDGFRA", "PDGFRB", "KIT", "FGFR1", "FGFR2", "FGFR3"],
    "PAZOPANIB": ["KDR", "FLT1", "FLT4", "PDGFRA", "PDGFRB", "FGFR1", "FGFR2", "FGFR3", "KIT"],
    "PAZOPANIB HYDROCHLORIDE": ["KDR", "FLT1", "FLT4", "PDGFRA", "PDGFRB", "FGFR1", "FGFR2", "FGFR3", "KIT"],
    "GEFITINIB": ["EGFR", "ERBB2", "ERBB4"],
    "NILOTINIB": ["ABL1", "ABL2", "KIT", "PDGFRA", "PDGFRB", "DDR1"],
    "DASATINIB": ["SRC", "ABL1", "ABL2", "LCK", "FYN", "LYN", "KIT", "PDGFRA", "EPHA2"],
    "SORAFENIB": ["RAF1", "BRAF", "KDR", "FLT3", "PDGFRA", "PDGFRB", "KIT", "RET"],
    "TOPOTECAN": ["TOP1"],
    "VINBLASTINE": ["TUBB", "TUBA1A"],
    "VINORELBINE": ["TUBB", "TUBA1A"],
    "PACLITAXEL": ["TUBB", "TUBA1A", "TUBA1B", "TUBA1C"],
    "THALIDOMIDE": ["CRBN", "DDB1", "IKZF3"],
}


# ============================================================
# Pathway-oriented grouping for explanation compression
# NOTE:
# - Used only for post-processing and LLM evidence shaping.
# ============================================================
CANCER_PATHWAY_MAP: Dict[str, Set[str]] = {
    "ANGIOGENESIS_RTK": {
        "KDR", "FLT1", "FLT4", "TEK", "TIE1",
        "PDGFRA", "PDGFRB",
        "FGFR1", "FGFR2", "FGFR3", "FGFR4",
        "MET", "AXL",
    },
    "ONCOGENIC_RTK": {
        "EGFR", "ERBB2", "ERBB3", "ERBB4",
        "ALK", "ROS1", "RET", "MET",
        "KIT", "IGF1R",
        "NTRK1", "NTRK2", "NTRK3",
        "FGFR1", "FGFR2", "FGFR3", "FGFR4",
        "AXL",
    },
    "SRC_FAMILY": {"SRC", "FYN", "LYN", "YES1", "LCK", "FGR", "HCK", "BLK", "FRK"},
    "JAK_STAT": {"JAK1", "JAK2", "JAK3", "TYK2", "STAT3", "STAT5A", "STAT5B"},
    "PI3K_AKT_MTOR": {"PIK3CA", "PIK3CB", "PIK3CD", "AKT1", "AKT2", "AKT3", "MTOR", "PDPK1", "INSR", "INSRR"},
    "MAPK_SIGNALING": {
        "RAF1", "BRAF",
        "MAP2K1", "MAP2K2", "MAP2K3", "MAP2K4", "MAP2K5", "MAP2K6",
        "MAPK1", "MAPK3", "MAPK7", "MAPK9", "MAPK10",
        "MAP3K1", "MAP3K2", "MAP3K3", "MAP3K4", "MAP3K7", "MAP3K11", "MAP3K12", "MAP3K13",
    },
    "CELL_CYCLE_CHECKPOINT": {
        "CDK4", "CDK5", "CDK6", "CDK7",
        "CHEK1", "CHEK2", "WEE1",
        "AURKA", "AURKB", "AURKC",
        "PLK2", "PLK4", "TTK",
    },
}


def _normalize_drug_name(drug_name: str) -> str:
    return str(drug_name).strip().upper()


def _normalize_targets(targets: Iterable[str]) -> List[str]:
    cleaned: List[str] = []
    seen: Set[str] = set()
    for t in targets:
        if not t:
            continue
        x = str(t).strip().upper()
        if not x or x in seen:
            continue
        seen.add(x)
        cleaned.append(x)
    return cleaned


def _infer_pathways(targets: Set[str]) -> List[str]:
    hits: List[Tuple[str, int]] = []
    for pathway, genes in CANCER_PATHWAY_MAP.items():
        overlap = targets & genes
        if overlap:
            hits.append((pathway, len(overlap)))
    hits.sort(key=lambda x: (-x[1], x[0]))
    return [p for p, _ in hits[:4]]


def _ordered_shared_targets(shared: Set[str]) -> List[str]:
    """
    Prefer shared targets that are more interpretable for drug-combination rationale.
    """
    priority_groups = [
        "ANGIOGENESIS_RTK",
        "ONCOGENIC_RTK",
        "SRC_FAMILY",
        "JAK_STAT",
        "PI3K_AKT_MTOR",
        "MAPK_SIGNALING",
        "CELL_CYCLE_CHECKPOINT",
    ]
    ordered: List[str] = []
    used: Set[str] = set()

    for group in priority_groups:
        for gene in sorted(shared & CANCER_PATHWAY_MAP[group]):
            if gene not in used:
                ordered.append(gene)
                used.add(gene)

    for gene in sorted(shared):
        if gene not in used:
            ordered.append(gene)
            used.add(gene)

    return ordered


def _select_priority_targets_for_drug(
    drug_name: str,
    all_targets: List[str],
    other_targets: List[str],
    max_n: int,
) -> List[str]:
    """
    Build an explanation-friendly target list for a drug:
    1) canonical drug priority targets (if present)
    2) pathway-relevant unique targets
    3) remaining unique targets
    """
    drug_key = _normalize_drug_name(drug_name)
    all_set = set(all_targets)
    other_set = set(other_targets)

    selected: List[str] = []
    used: Set[str] = set()

    # Step 1: canonical pharmacology first
    for t in DRUG_EXPLANATION_PRIORITY.get(drug_key, []):
        if t in all_set and t not in used:
            selected.append(t)
            used.add(t)
            if len(selected) >= max_n:
                return selected

    # Step 2: pathway-relevant unique targets
    priority_union = set().union(*CANCER_PATHWAY_MAP.values())
    unique_targets = [x for x in all_targets if x not in other_set]
    for t in unique_targets:
        if t in priority_union and t not in used:
            selected.append(t)
            used.add(t)
            if len(selected) >= max_n:
                return selected

    # Step 3: fill with remaining unique targets
    for t in unique_targets:
        if t not in used:
            selected.append(t)
            used.add(t)
            if len(selected) >= max_n:
                return selected

    # Step 4: if still not enough, allow non-unique targets
    for t in all_targets:
        if t not in used:
            selected.append(t)
            used.add(t)
            if len(selected) >= max_n:
                return selected

    return selected


def compress_target_evidence(
    drug_a_name: str,
    targets_a: Iterable[str],
    drug_b_name: str,
    targets_b: Iterable[str],
    max_shared: int = 10,
    max_unique_each: int = 6,
) -> Dict[str, Any]:
    """
    Compress very long target lists into a more explanation-friendly summary.

    Important:
    - This is only for API / LLM evidence summarization.
    - Model inference still uses the original target IDs.
    """
    a = _normalize_targets(targets_a)
    b = _normalize_targets(targets_b)

    set_a = set(a)
    set_b = set(b)

    shared = set_a & set_b
    ordered_shared = _ordered_shared_targets(shared)[:max_shared]

    selected_a = _select_priority_targets_for_drug(
        drug_name=drug_a_name,
        all_targets=a,
        other_targets=b,
        max_n=max_unique_each,
    )
    selected_b = _select_priority_targets_for_drug(
        drug_name=drug_b_name,
        all_targets=b,
        other_targets=a,
        max_n=max_unique_each,
    )

    pathways = _infer_pathways(set(ordered_shared) | set(selected_a) | set(selected_b))

    return {
        "drug_a_targets_raw": a,
        "drug_b_targets_raw": b,
        "drug_a_targets_raw_count": len(a),
        "drug_b_targets_raw_count": len(b),
        "shared_targets": ordered_shared,
        "drug_a_priority_targets": selected_a,
        "drug_b_priority_targets": selected_b,
        "pathway_summary": pathways,
    }


class SynAgentKGPlatformService:
    def __init__(self, config: AppConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.llm_client = LLMClient(config)
        self.literature_store = LiteratureEvidenceStore(config.literature_evidence_json)

        self.model_cfg = self._load_yaml(config.model_config_path)
        self.reference_df = pd.read_csv(config.reference_data_csv)

        self.target_mean = float(
            pd.to_numeric(self.reference_df["synergy_loewe"], errors="coerce").dropna().mean()
        )
        self.target_std = float(
            pd.to_numeric(self.reference_df["synergy_loewe"], errors="coerce").dropna().std()
        )
        if not np.isfinite(self.target_std) or self.target_std == 0:
            self.target_std = 1.0

        self.drug_smiles_map = self._load_pickle(config.smiles_map_path)
        self.semantic_embeddings = self._load_pickle(config.semantic_embeddings_path)
        self.cell_features = self._load_pickle(config.cell_feature_path)
        self.drug_targets_bundle = self._load_pickle(config.drug_targets_path)
        self.drug_motif_map = self._load_pickle(config.drug_motif_ids_path)
        self.motif_vocab = self._load_pickle(config.motif_vocab_path)

        self.drug_targets_map = (
            self.drug_targets_bundle.get("mapping", {})
            if isinstance(self.drug_targets_bundle, dict)
            else {}
        )
        self.target_to_id = (
            self.drug_targets_bundle.get("target_to_id", {})
            if isinstance(self.drug_targets_bundle, dict)
            else {}
        )

        self.num_total_targets = len(self.target_to_id)
        self.max_targets = 61
        self.max_motifs = 32
        self.embedding_dim = self._infer_embedding_dim()

        self.cell_line_to_id = self._build_cell_line_to_id(self.reference_df)
        self.num_cell_lines = len(self.cell_line_to_id) + 1
        self.use_expression = len(self.cell_features) > 0
        self.num_genes = len(next(iter(self.cell_features.values()))) if self.cell_features else 19205
        self.num_motifs = len(self.motif_vocab) + 1 if isinstance(self.motif_vocab, dict) else 0

        self.model = self._load_model().to(self.device)
        self.model.eval()

    @staticmethod
    def _load_yaml(path: Path) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _load_pickle(path: Path) -> Any:
        with open(path, "rb") as f:
            return pickle.load(f)

    def _infer_embedding_dim(self) -> int:
        if not self.semantic_embeddings:
            return 768
        first = next(iter(self.semantic_embeddings.values()))
        return int(np.asarray(first).shape[0])

    @staticmethod
    def _build_cell_line_to_id(reference_df: pd.DataFrame) -> Dict[str, int]:
        if "cell_line_id" not in reference_df.columns:
            return {}
        unique_cells = sorted(reference_df["cell_line_id"].astype(str).str.strip().unique().tolist())
        return {cid: idx + 1 for idx, cid in enumerate(unique_cells)}

    def _load_model(self) -> SynAgentKGSynergy:
        model_config = self.model_cfg.get("model", {})
        adjusted_num_targets = self.num_total_targets + 1 if self.num_total_targets > 0 else 0


        print("[DEBUG] model_config.hidden_dim =", model_config.get("hidden_dim"))
        print("[DEBUG] model_config.num_structural_layers =", model_config.get("num_structural_layers"))
        print("[DEBUG] model_config.num_heads =", model_config.get("num_heads"))
        print("[DEBUG] model_config.dropout =", model_config.get("dropout"))
        print("[DEBUG] model_config.use_kg_augmentation =", model_config.get("use_kg_augmentation"))
        print("[DEBUG] model_config.use_motif_gnn =", model_config.get("use_motif_gnn"))

        model = SynAgentKGSynergy(
            hidden_dim=model_config.get("hidden_dim", 128),
            node_dim=get_node_dim(),
            edge_dim=get_edge_dim(),
            semantic_dim=self.embedding_dim,
            num_structural_layers=model_config.get("num_structural_layers", 3),
            num_heads=model_config.get("num_heads", 4),
            dropout=model_config.get("dropout", 0.1),
            num_cell_lines=self.num_cell_lines,
            use_cell_line=(self.num_cell_lines > 1),
            use_expression=self.use_expression,
            num_genes=self.num_genes,
            num_total_targets=adjusted_num_targets,
            use_kg_augmentation=model_config.get("use_kg_augmentation", False),
            pathway_matrix_path=(
                str(self.config.pathway_manager_path)
                if model_config.get("use_kg_augmentation", False)
                else None
            ),
            use_motif_gnn=model_config.get("use_motif_gnn", False),
            motif_vocab_size=self.num_motifs,
        )

        state = torch.load(self.config.model_checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state_dict = state["model_state_dict"]
        else:
            state_dict = state

        model.load_state_dict(state_dict, strict=False)
        return model

    def list_drugs(self) -> List[str]:
        return sorted(self.drug_smiles_map.keys())

    def list_cell_lines(self) -> List[str]:
        return sorted(self.cell_line_to_id.keys())

    def _get_target_ids(self, drug_name: str) -> torch.Tensor:
        t_ids = [
            self.target_to_id[t]
            for t in self.drug_targets_map.get(drug_name, [])
            if t in self.target_to_id
        ]
        if len(t_ids) < self.max_targets:
            t_ids = t_ids + [0] * (self.max_targets - len(t_ids))
        else:
            t_ids = t_ids[: self.max_targets]
        return torch.tensor([t_ids], dtype=torch.long, device=self.device)

    def _get_motif_ids(self, drug_name: str) -> torch.Tensor:
        m_ids = self.drug_motif_map.get(drug_name, [])
        if len(m_ids) < self.max_motifs:
            m_ids = m_ids + [0] * (self.max_motifs - len(m_ids))
        else:
            m_ids = m_ids[: self.max_motifs]
        return torch.tensor([m_ids], dtype=torch.long, device=self.device)

    def _get_semantic_embedding(self, drug_name: str) -> torch.Tensor:
        if drug_name not in self.semantic_embeddings:
            raise ValueError(f"Unknown drug for semantic embedding: {drug_name}")
        arr = np.asarray(self.semantic_embeddings[drug_name], dtype=np.float32)
        return torch.tensor(arr, dtype=torch.float32, device=self.device).unsqueeze(0)

    def _get_cell_line_inputs(self, cell_line: str) -> Tuple[torch.Tensor, torch.Tensor | None]:
        if cell_line not in self.cell_line_to_id:
            raise ValueError(f"Unknown cell line: {cell_line}")
        cell_line_id = torch.tensor([self.cell_line_to_id[cell_line]], dtype=torch.long, device=self.device)
        expression = None
        if cell_line in self.cell_features:
            expression = torch.tensor(
                np.asarray(self.cell_features[cell_line], dtype=np.float32),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
        return cell_line_id, expression

    def _get_graph_inputs(self, drug_a: str, drug_b: str):
        graph1 = smiles_to_graph(self.drug_smiles_map.get(drug_a, ""))
        graph2 = smiles_to_graph(self.drug_smiles_map.get(drug_b, ""))
        has_structure = graph1 is not None and graph2 is not None
        if not has_structure:
            return (
                None,
                None,
                None,
                None,
                torch.tensor([0.0], dtype=torch.float32, device=self.device),
            )
        batch = Batch.from_data_list([graph1, graph2]).to(self.device)
        return (
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.batch,
            torch.tensor([1.0], dtype=torch.float32, device=self.device),
        )

    def _build_structured_evidence(
        self,
        request: PredictionRequest,
        prediction: PredictionCoreOutput,
    ) -> StructuredEvidence:
        literature = self.literature_store.lookup(request.drug_a, request.drug_b)

        compressed = compress_target_evidence(
            request.drug_a,
            self.drug_targets_map.get(request.drug_a, []),
            request.drug_b,
            self.drug_targets_map.get(request.drug_b, []),
            max_shared=10,
            max_unique_each=6,
        )


        return StructuredEvidence(
            drug_a_targets=compressed["drug_a_priority_targets"],
            drug_b_targets=compressed["drug_b_priority_targets"],
            drug_a_motifs=self.drug_motif_map.get(request.drug_a, [])[:10],
            drug_b_motifs=self.drug_motif_map.get(request.drug_b, [])[:10],
            cell_line_present=request.cell_line in self.cell_line_to_id,
            cell_line_name=request.cell_line,
            literature=literature,
        )

    def _evidence_items_for_llm(
        self,
        request: PredictionRequest,
        prediction: PredictionCoreOutput,
        structured: StructuredEvidence,
    ) -> List[Dict[str, Any]]:
        compressed = compress_target_evidence(
            request.drug_a,
            self.drug_targets_map.get(request.drug_a, []),
            request.drug_b,
            self.drug_targets_map.get(request.drug_b, []),
            max_shared=10,
            max_unique_each=6,
        )

        evidence: List[Dict[str, Any]] = []

        evidence.append({
            "source_id": "S1",
            "source_type": "model_output",
            "title": "SynAgent-KG prediction",
            "snippet": (
                f"Predicted synergy score={prediction.synergy_score:.4f}; "
                f"label_score={prediction.synergy_label_score:.4f}; "
                f"label={prediction.synergy_label}"
            ),
            "meta": {},
        })

        evidence.append({
            "source_id": "S2",
            "source_type": "structured_features",
            "title": "Drug A prioritized targets",
            "snippet": (
                ", ".join(structured.drug_a_targets)
                if structured.drug_a_targets
                else "No mapped targets available"
            ),
            "meta": {
                "drug": request.drug_a,
                "raw_target_count": compressed["drug_a_targets_raw_count"],
                "raw_targets": compressed["drug_a_targets_raw"],
            },
        })

        evidence.append({
            "source_id": "S3",
            "source_type": "structured_features",
            "title": "Drug B prioritized targets",
            "snippet": (
                ", ".join(structured.drug_b_targets)
                if structured.drug_b_targets
                else "No mapped targets available"
            ),
            "meta": {
                "drug": request.drug_b,
                "raw_target_count": compressed["drug_b_targets_raw_count"],
                "raw_targets": compressed["drug_b_targets_raw"],
            },
        })

        evidence.append({
            "source_id": "S4",
            "source_type": "structured_features",
            "title": "Shared targets and pathway summary",
            "snippet": (
                f"Shared targets: "
                f"{', '.join(compressed['shared_targets']) if compressed['shared_targets'] else 'None'}; "
                f"Pathway summary: "
                f"{', '.join(compressed['pathway_summary']) if compressed['pathway_summary'] else 'No dominant pathway grouping'}"
            ),
            "meta": {},
        })

        evidence.append({
            "source_id": "S5",
            "source_type": "cell_line_context",
            "title": "Cell line context",
            "snippet": (
                f"Cell line={request.cell_line}; "
                f"present_in_training_mapping={structured.cell_line_present}"
            ),
            "meta": {},
        })

        next_idx = 6
        for item in structured.literature:
            source_id = getattr(item, "source_id", None) or f"L{next_idx}"
            evidence.append({
                "source_id": source_id,
                "source_type": item.source_type,
                "title": item.title,
                "snippet": item.snippet,
                "meta": item.meta,
            })
            next_idx += 1

        return evidence

    @torch.no_grad()
    def predict(self, request: PredictionRequest) -> PredictionResponse:
        if request.drug_a not in self.drug_smiles_map:
            raise ValueError(f"Unknown drug: {request.drug_a}")
        if request.drug_b not in self.drug_smiles_map:
            raise ValueError(f"Unknown drug: {request.drug_b}")
        if request.cell_line not in self.cell_line_to_id:
            raise ValueError(f"Unknown cell line: {request.cell_line}")

        struct_x, struct_edge_index, struct_edge_attr, struct_batch, has_structure = self._get_graph_inputs(
            request.drug_a, request.drug_b
        )
        sem_emb1 = self._get_semantic_embedding(request.drug_a)
        sem_emb2 = self._get_semantic_embedding(request.drug_b)
        target_ids1 = self._get_target_ids(request.drug_a)
        target_ids2 = self._get_target_ids(request.drug_b)
        motif_ids1 = self._get_motif_ids(request.drug_a)
        motif_ids2 = self._get_motif_ids(request.drug_b)
        cell_line_id, cell_line_expression = self._get_cell_line_inputs(request.cell_line)

        reg_pred, cls_pred = self.model(
            struct_x=struct_x,
            struct_edge_index=struct_edge_index,
            struct_edge_attr=struct_edge_attr,
            struct_batch=struct_batch,
            sem_emb_drug1=sem_emb1,
            sem_emb_drug2=sem_emb2,
            target_ids1=target_ids1,
            target_ids2=target_ids2,
            cell_line_id=cell_line_id,
            cell_line_expression=cell_line_expression,
            has_structure=has_structure,
            data_has_structure=has_structure,
            motif_ids1=motif_ids1,
            motif_ids2=motif_ids2,
        )

        scaled_score = float(reg_pred.detach().cpu().numpy().reshape(-1)[0])
        synergy_score = scaled_score * self.target_std + self.target_mean


        synergy_label_score = float(cls_pred.detach().cpu().numpy().reshape(-1)[0])


        synergy_label = "synergistic" if synergy_label_score >= 0.0 else "non-synergistic"

        prediction = PredictionCoreOutput(
            synergy_score=float(synergy_score),
            synergy_label_score=synergy_label_score,
            synergy_label=synergy_label,
            has_structure=bool(has_structure.item() > 0),
        )

        structured = self._build_structured_evidence(request, prediction)
        explanation = None
        if request.explain:
            explanation = self.explain(request, prediction, structured)

        return PredictionResponse(
            request=request,
            prediction=prediction,
            structured_evidence=structured,
            explanation=explanation,
        )

    def explain(
        self,
        request: PredictionRequest,
        prediction: PredictionCoreOutput,
        structured: StructuredEvidence,
    ) -> ExplanationPayload:
        evidence_items = self._evidence_items_for_llm(request, prediction, structured)

        prompt_payload = build_llm_payload_for_prompt(
            drug_a=request.drug_a,
            drug_b=request.drug_b,
            cell_line=request.cell_line,
            prediction=prediction.model_dump(),
            structured_evidence=structured.model_dump(),
            evidence_items=evidence_items,
        )

        if not self.llm_client.enabled:
            summary = (
                f"LLM is not enabled. Predicted score={prediction.synergy_score:.4f}, "
                f"label={prediction.synergy_label}. Structured evidence is available but no remote model call was made."
            )
            return ExplanationPayload(
                summary=summary,
                raw_text=summary,
                references=structured.literature,
            )

        raw = self.llm_client.chat_json(
            build_system_prompt(),
            build_user_prompt(prompt_payload),
        )
        raw.setdefault("references", [item.model_dump() for item in structured.literature])
        raw.setdefault("raw_text", json.dumps(raw, ensure_ascii=False))
        return ExplanationPayload(**raw)
