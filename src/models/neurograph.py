import torch
import torch.nn as nn
import pickle
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict

from src.models.structural_tower import StructuralTower
from src.models.structural_tower_v3 import MotifAwareStructuralTower
from src.models.semantic_tower import SemanticTower
from src.models.cell_line_tower import CellLineTower
from src.models.target_tower import TargetTower
from src.models.target_tower_v3 import KnowledgeAwareTargetTower
from src.models.drug_interaction import DrugInteractionModule
from src.models.context_fusion import ContextAwareFusion
from src.models.multi_task_head import MultiTaskHead

logger = logging.getLogger(__name__)


class NeuroGraphSynergy(nn.Module):

    def __init__(
        self,
        node_dim: Optional[int] = None,
        edge_dim: Optional[int] = None,
        semantic_dim: int = 768,
        hidden_dim: int = 128,
        num_structural_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_cell_lines: int = 1,
        use_cell_line: bool = True,
        use_expression: bool = False,
        num_genes: int = 2000,
        num_total_targets: int = 0,
        use_kg_augmentation: bool = False, # V3.0 Flag
        pathway_matrix_path: Optional[str] = None, # V3.0 Path
        use_motif_gnn: bool = False, # V3.0 Flag: Motif GNN
        motif_vocab_size: int = 0    # V3.0 Param: Motif Vocab Size
    ):
        super().__init__()


        self.use_structure = num_structural_layers > 0
        self.use_motif_gnn = use_motif_gnn
        
        if self.use_structure:
            if use_motif_gnn and motif_vocab_size > 0:
                logger.info(f"V3.0 Upgrade: Initializing MotifAwareStructuralTower (Vocab Size: {motif_vocab_size})")
                self.structural_tower = MotifAwareStructuralTower(
                    node_dim=node_dim, edge_dim=edge_dim, 
                    motif_vocab_size=motif_vocab_size,
                    hidden_dim=hidden_dim, num_layers=num_structural_layers, 
                    num_heads=num_heads, dropout=dropout
                )
            else:
                self.structural_tower = StructuralTower(
                    node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim,
                    num_layers=num_structural_layers, num_heads=num_heads, dropout=dropout
                )
        
        self.semantic_tower = SemanticTower(input_dim=semantic_dim, hidden_dim=hidden_dim, dropout=dropout)

        self.use_targets = num_total_targets > 0
        if self.use_targets:
            if use_kg_augmentation and pathway_matrix_path:
                logger.info(f"V3.0 Upgrade: Loading Knowledge Graph Matrix from {pathway_matrix_path}")
                try:
                    with open(pathway_matrix_path, 'rb') as f:
                        manager = pickle.load(f)
                    matrix = manager.get_gene_pathway_matrix()


                    self.target_tower = KnowledgeAwareTargetTower(
                        num_targets=num_total_targets,
                        gene_pathway_matrix=matrix,
                        hidden_dim=hidden_dim,
                        dropout=dropout
                    )
                    logger.info("V3.0 Upgrade: KnowledgeAwareTargetTower initialized successfully.")
                except Exception as e:
                    logger.error(f"Failed to load Pathway Matrix: {e}. Fallback to V2.1 TargetTower.")
                    self.target_tower = TargetTower(num_targets=num_total_targets, hidden_dim=hidden_dim, dropout=dropout)
            else:
                self.target_tower = TargetTower(num_targets=num_total_targets, hidden_dim=hidden_dim, dropout=dropout)

        self.use_cell_line = use_cell_line and num_cell_lines > 1
        if self.use_cell_line:
            self.cell_line_tower = CellLineTower(
                num_cell_lines=num_cell_lines, embedding_dim=128, hidden_dim=hidden_dim,
                dropout=dropout, use_expression=use_expression, num_genes=num_genes
            )


        self.struct_interaction = DrugInteractionModule(hidden_dim, dropout=dropout)
        self.sem_interaction = DrugInteractionModule(hidden_dim, dropout=dropout)
        if self.use_targets:
            self.target_interaction = DrugInteractionModule(hidden_dim, dropout=dropout)


        self.fusion = ContextAwareFusion(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout)


        self.multi_task_head = MultiTaskHead(input_dim=hidden_dim, hidden_dim=hidden_dim // 2, dropout=dropout)


        self.use_contrastive = False
        self.contrastive_module = None

    def forward(
        self,
        struct_x: Optional[torch.Tensor] = None,
        struct_edge_index: Optional[torch.Tensor] = None,
        struct_edge_attr: Optional[torch.Tensor] = None,
        struct_batch: Optional[torch.Tensor] = None,
        sem_emb_drug1: Optional[torch.Tensor] = None,
        sem_emb_drug2: Optional[torch.Tensor] = None,
        target_ids1: Optional[torch.Tensor] = None,
        target_ids2: Optional[torch.Tensor] = None,
        cell_line_id: Optional[torch.Tensor] = None,
        cell_line_expression: Optional[torch.Tensor] = None,
        has_structure: Optional[torch.Tensor] = None,
        data_has_structure: Optional[torch.Tensor] = None,
        # V3.0 Motif Inputs
        motif_ids1: Optional[torch.Tensor] = None,
        motif_ids2: Optional[torch.Tensor] = None,
        return_features: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:

        batch_size = sem_emb_drug1.shape[0] if sem_emb_drug1 is not None else 1
        device = sem_emb_drug1.device if sem_emb_drug1 is not None else torch.device('cpu')


        if self.use_structure and struct_x is not None and struct_edge_index is not None:
            if self.use_motif_gnn and motif_ids1 is not None and motif_ids2 is not None:


                


                
                filtering_mask = data_has_structure if data_has_structure is not None else has_structure
                
                if filtering_mask is not None:
                     mask_bool = filtering_mask.bool()
                     valid_m1 = motif_ids1[mask_bool]
                     valid_m2 = motif_ids2[mask_bool]
                     combined_motif_ids = torch.cat([valid_m1, valid_m2], dim=0)
                else:
                     combined_motif_ids = torch.cat([motif_ids1, motif_ids2], dim=0)
                
                raw_struct = self.structural_tower(
                    struct_x, struct_edge_index, struct_edge_attr, struct_batch, 
                    motif_ids=combined_motif_ids
                )
            else:
                # V2.1 Behavior or fallback
                raw_struct = self.structural_tower(struct_x, struct_edge_index, struct_edge_attr, struct_batch)
            
            s_d1, s_d2 = self._align_structure_features(raw_struct, batch_size, data_has_structure, has_structure, device)
        else:
            s_d1 = s_d2 = torch.zeros(batch_size, self.structural_tower.hidden_dim, device=device)


        m_d1 = self.semantic_tower(sem_emb_drug1)
        m_d2 = self.semantic_tower(sem_emb_drug2)


        if self.use_targets and target_ids1 is not None:
            t_d1 = self.target_tower(target_ids1)
            t_d2 = self.target_tower(target_ids2)
        else:
            t_d1 = t_d2 = torch.zeros(batch_size, self.structural_tower.hidden_dim, device=device)


        if self.use_cell_line and cell_line_id is not None:
            c_repr = self.cell_line_tower(cell_line_id, expression_vector=cell_line_expression)
        else:
            c_repr = torch.zeros(batch_size, self.structural_tower.hidden_dim, device=device)


        struct_pair = self.struct_interaction(s_d1, s_d2)
        sem_pair = self.sem_interaction(m_d1, m_d2)

        interaction_list = [sem_pair]

        if has_structure is not None:
            struct_pair = struct_pair * has_structure.float().view(-1, 1)
        interaction_list.append(struct_pair)

        if self.use_targets:
            target_pair = self.target_interaction(t_d1, t_d2)
            interaction_list.append(target_pair)


        interaction_stack = torch.stack(interaction_list, dim=1)
        fused_repr = self.fusion(interaction_stack, c_repr)


        reg_pred, cls_pred = self.multi_task_head(fused_repr)


        features = None
        if return_features:


            features = {
                'struct_drug1': s_d1,
                'struct_drug2': s_d2,
                'sem_drug1': m_d1,
                'sem_drug2': m_d2,
                'fused_repr': fused_repr
            }

        if return_features:
            return reg_pred, cls_pred, features
        return reg_pred, cls_pred

    def _align_structure_features(self, raw_repr, batch_size, data_has_structure, has_structure, device):
        hidden_dim = self.structural_tower.hidden_dim
        d1 = torch.zeros(batch_size, hidden_dim, device=device)
        d2 = torch.zeros(batch_size, hidden_dim, device=device)
        mask = data_has_structure if data_has_structure is not None else has_structure
        if mask is not None:
            mask_bool = mask.bool()
            num_valid = mask_bool.sum().item()
            if raw_repr.shape[0] == int(num_valid * 2):
                d1[mask_bool] = raw_repr[:int(num_valid)]
                d2[mask_bool] = raw_repr[int(num_valid):]
        elif raw_repr.shape[0] == batch_size * 2:
            d1, d2 = raw_repr[:batch_size], raw_repr[batch_size:]
        return d1, d2
