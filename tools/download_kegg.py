import requests
import pandas as pd
from pathlib import Path
import logging
import time
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


ORGANISM = "hsa"  # Homo sapiens
DATA_DIR = Path("data/processed")
DATA_DIR.mkdir(parents=True, exist_ok=True)

def get_kegg_text(url: str, retry: int = 5) -> Optional[str]:
    for i in range(retry):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            return response.text
        except Exception as e:
            wait_time = (i + 1) * 2
            logger.warning(f"Request failed ({i+1}/{retry}): {url} - {e}. Retrying in {wait_time}s...")
            time.sleep(wait_time)
    logger.error(f"Failed to fetch {url} after {retry} attempts.")
    return None

def fetch_kegg_data(output_gmt_path: Path):
    logger.info(">>> 开始从 KEGG API 获取真实数据 (这可能需要几分钟)...")


    url_path = f"http://rest.kegg.jp/list/pathway/{ORGANISM}"
    content_path = get_kegg_text(url_path)
    if not content_path: return False
    
    pathway_desc = {}
    for line in content_path.strip().split("\n"):
        if not line: continue
        parts = line.split("\t")
        if len(parts) >= 2:
            pid = parts[0].replace("path:", "")
            desc = parts[1].replace(f" - {ORGANISM} (human)", "").replace(f" - {ORGANISM}", "")
            if "Global map" not in desc and "Overview" not in desc:
                pathway_desc[pid] = desc
    
    logger.info(f"获取到 {len(pathway_desc)} 条通路描述")


    url_link = f"http://rest.kegg.jp/link/pathway/{ORGANISM}"
    content_link = get_kegg_text(url_link)
    if not content_link: return False

    pathway_genes_entrez = {} 
    for line in content_link.strip().split("\n"):
        if not line: continue
        parts = line.split("\t")
        if len(parts) >= 2:
            gene_id = parts[0].replace(f"{ORGANISM}:", "")
            path_id = parts[1].replace("path:", "")
            
            if path_id in pathway_desc:
                if path_id not in pathway_genes_entrez:
                    pathway_genes_entrez[path_id] = set()
                pathway_genes_entrez[path_id].add(gene_id)


    logger.info("获取基因 Symbol 映射 (数据量较大，请耐心等待)...")
    url_gene = f"http://rest.kegg.jp/list/{ORGANISM}"
    content_gene = get_kegg_text(url_gene)
    if not content_gene: return False

    entrez_to_symbol = {}
    sample_printed = False
    
    for line in content_gene.strip().split("\n"):
        if not line: continue
        parts = line.split("\t")
        if len(parts) < 2: continue
        
        entrez_id = parts[0].replace(f"{ORGANISM}:", "")
        


        # 1. "hsa:1234 \t Symbol, Alias; Desc" (2 columns)
        # 2. "hsa:1234 \t type \t loc \t Symbol; Desc" (4 columns)
        
        if len(parts) >= 4:
            info_part = parts[3]
        else:
            info_part = parts[1]
            


        if len(info_part) < 10 and ";" not in info_part and len(parts) > 2:

             for p in parts[1:]:
                 if ";" in p:
                     info_part = p
                     break
        


        try:
            symbols_part = info_part.split(";")[0]
            symbol = symbols_part.split(",")[0].strip()
            

            if symbol in ["CDS", "tRNA", "rRNA", "ncRNA", "Gene"]:
                continue
                
            entrez_to_symbol[entrez_id] = symbol
            
            if not sample_printed:
                logger.info(f"Sample Gene Parsing: {line} -> {symbol}")
                sample_printed = True
        except:
            continue

    logger.info(f"获取到 {len(entrez_to_symbol)} 个基因的 Symbol 映射")


    logger.info(f"正在生成 GMT 文件: {output_gmt_path} ...")
    
    valid_pathways = 0
    with open(output_gmt_path, 'w', encoding='utf-8') as f:
        for pid, genes_entrez in pathway_genes_entrez.items():
            desc = pathway_desc.get(pid, pid)
            gmt_name = f"KEGG_{desc.upper().replace(' ', '_').replace('-', '_').replace('/', '_').replace(':', '')}"
            
            gene_symbols = set() # Use set to dedup
            for gid in genes_entrez:
                if gid in entrez_to_symbol:
                    gene_symbols.add(entrez_to_symbol[gid])
            
            if len(gene_symbols) >= 5: 
                line = f"{gmt_name}\thttp://kegg.jp/entry/{pid}\t" + "\t".join(sorted(list(gene_symbols))) + "\n"
                f.write(line)
                valid_pathways += 1

    logger.info(f"成功生成 {valid_pathways} 条有效通路数据！")
    

    if valid_pathways > 0:
        with open(output_gmt_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            parts = first_line.split('\t')
            if len(parts) > 2:
                logger.info(f"GMT 文件校验 - 第一行包含 {len(parts)-2} 个基因: {parts[2:7]}...")
            else:
                logger.warning("GMT 文件校验警告: 第一行似乎没有基因数据")

    return True

if __name__ == "__main__":
    fetch_kegg_data(DATA_DIR / "c2.cp.kegg.v2023.1.Hs.symbols.gmt")
