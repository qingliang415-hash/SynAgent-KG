import pickle
import logging
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.features.pathway_manager import PathwayManager
# Import local tool
sys.path.append(str(Path(__file__).resolve().parent))
from download_kegg import fetch_kegg_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GMT_FILENAME = "c2.cp.kegg.v2023.1.Hs.symbols.gmt"

def main():
    data_dir = Path("data/processed")
    data_dir.mkdir(parents=True, exist_ok=True)
    

    target_file = data_dir / "drug_targets.pkl"
    if not target_file.exists():
        logger.error(f"Target file not found: {target_file}")
        return

    logger.info(f"Loading targets from {target_file}...")
    with open(target_file, 'rb') as f:
        target_data = pickle.load(f)
    
    target_to_id = target_data['target_to_id']
    id_to_gene = {v: k for k, v in target_to_id.items()}
    max_id = max(id_to_gene.keys()) if id_to_gene else 0
    
    sorted_gene_list = ["<PAD>"]
    for i in range(1, max_id + 1):
        if i in id_to_gene:
            sorted_gene_list.append(id_to_gene[i])
        else:
            sorted_gene_list.append(f"<UNK_{i}>")
            
    logger.info(f"Constructed ordered gene list with {len(sorted_gene_list)} entries.")


    gmt_path = data_dir / GMT_FILENAME
    

    need_download = True
    if gmt_path.exists() and not os.environ.get("FORCE_DOWNLOAD"):
        try:
            with open(gmt_path, 'r', encoding='utf-8') as f:
                if sum(1 for _ in f) > 50:
                    need_download = False
                    logger.info("Existing GMT file seems valid. Skipping download.")
        except:
            pass
            
    if need_download:
        logger.info("Fetching fresh data from KEGG API...")
        if not fetch_kegg_data(gmt_path):
            logger.error("Failed to fetch KEGG data. Please check network.")
            return


    manager = PathwayManager(sorted_gene_list, gmt_path)


    output_path = data_dir / "pathway_manager.pkl"
    with open(output_path, 'wb') as f:
        pickle.dump(manager, f)

    logger.info(f"Pathway data prepared: {output_path}")
    

    matrix = manager.get_gene_pathway_matrix()
    covered_genes = (matrix.sum(dim=1) > 0).sum().item()
    logger.info(f"Generated Matrix Shape: {matrix.shape}")
    logger.info(f"Genes covered by pathways: {covered_genes}/{len(sorted_gene_list)} ({covered_genes/len(sorted_gene_list):.2%})")

if __name__ == "__main__":
    main()
