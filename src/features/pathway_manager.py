import logging
import torch
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class PathwayManager:

    def __init__(self, gene_list: List[str], pathway_file: Optional[Path] = None):
        self.gene_list = [g.upper().strip() for g in gene_list]
        self.gene_to_idx = {g: i for i, g in enumerate(self.gene_list)}
        self.num_genes = len(gene_list)

        self.pathways: Dict[str, List[str]] = {}  # Pathway Name -> [Gene Names]
        self.pathway_list: List[str] = []

        if pathway_file and pathway_file.exists():
            self._load_gmt(pathway_file)
        else:
            # Strict mode: Do not create dummy pathways for high-quality research
            error_msg = f"Pathway file not found: {pathway_file}. Cannot proceed without real biological data."
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

    def _load_gmt(self, path: Path):
        logger.info(f"Loading GMT from {path}...")
        try:
            matched_genes_count = 0
            total_genes_in_gmt = 0
            
            # Debug: Print sample of target genes
            logger.info(f"Target Gene List Sample (First 5): {self.gene_list[1:6]}") # Skip PAD

            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) < 3:
                        continue
                    name = parts[0]
                    # description = parts[1]
                    genes = [g.upper().strip() for g in parts[2:]]
                    
                    total_genes_in_gmt += len(genes)
                    

                    valid_genes = [g for g in genes if g in self.gene_to_idx]
                    matched_genes_count += len(valid_genes)
                    
                    if valid_genes:
                        self.pathways[name] = valid_genes
            
            if not self.pathways:

                logger.error("GMT Loading Failed: No overlap found between GMT genes and Target genes.")
                logger.error(f"Total Genes in GMT parsed: {total_genes_in_gmt}")
                logger.error(f"Total Target Genes expected: {len(self.gene_to_idx)}")
                raise ValueError("No valid pathways found in GMT file matching the gene list.")

            self.pathway_list = sorted(list(self.pathways.keys()))
            logger.info(f"Loaded {len(self.pathways)} pathways from {path}")
            logger.info(f"Total matched gene occurrences: {matched_genes_count}")
            
        except Exception as e:
            logger.error(f"Failed to load GMT: {e}")
            raise e

    def get_gene_pathway_matrix(self) -> torch.Tensor:
        num_pathways = len(self.pathway_list)
        if num_pathways == 0:
            return torch.zeros((self.num_genes, 1), dtype=torch.float32)

        matrix = torch.zeros((self.num_genes, num_pathways), dtype=torch.float32)

        for p_idx, p_name in enumerate(self.pathway_list):
            for gene in self.pathways[p_name]:

                if gene in self.gene_to_idx:
                    g_idx = self.gene_to_idx[gene]
                    matrix[g_idx, p_idx] = 1.0

        return matrix
