import argparse
import logging
import pickle
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def normalize_drug_name(name: str) -> str:
    if pd.isna(name) or not name:
        return ""
    name = str(name).strip().lower()

    name = re.sub(r'[^\w\s-]', '', name)

    name = re.sub(r'\s+', ' ', name)
    return name.strip()


def query_chembl_database(db_path: str) -> pd.DataFrame:
    logger.info(f"连接 ChEMBL 数据库: {db_path}")
    
    if not Path(db_path).exists():
        raise FileNotFoundError(f"ChEMBL 数据库文件未找到: {db_path}")

    conn = sqlite3.connect(db_path)
    


    query = """
    SELECT DISTINCT
        md.chembl_id AS Compound_ChEMBL_ID,
        md.pref_name AS Compound_Name,
        ms.synonyms AS Alt_Name,
        cs.component_synonym AS Target_Gene_Symbol,
        act.standard_type,
        act.standard_value
    FROM
        molecule_dictionary md
        -- 关联活性数据
        JOIN activities act ON md.molregno = act.molregno
        JOIN assays a ON act.assay_id = a.assay_id
        JOIN target_dictionary td ON a.tid = td.tid
        JOIN target_components tc ON td.tid = tc.tid
        JOIN component_synonyms cs ON tc.component_id = cs.component_id
        -- 关联同义词表 (Left Join 以保留没有别名的药物)
        LEFT JOIN molecule_synonyms ms ON md.molregno = ms.molregno
    WHERE
        cs.syn_type = 'GENE_SYMBOL'
        AND td.organism = 'Homo sapiens'
        -- [关键过滤] 只保留有效活性数据
        AND act.standard_value <= 10000        -- 阈值: 10 uM
        AND act.standard_type IN ('IC50', 'Ki', 'Kd', 'EC50')
        AND act.standard_relation IN ('=', '<')
        AND md.pref_name IS NOT NULL;
    """
    
    logger.info("执行 SQL 查询 (可能需要几分钟，请耐心等待)...")
    try:
        df = pd.read_sql_query(query, conn)
    except Exception as e:
        logger.error(f"SQL 查询失败: {e}")
        conn.close()
        raise e
        
    conn.close()
    
    logger.info(f"查询完成，获得 {len(df)} 条原始记录")
    return df


def build_drug_target_mapping(
    chembl_df: pd.DataFrame,
    drugcomb_drugs: Set[str],
    use_fuzzy_match: bool = True
) -> Dict[str, List[str]]:
    logger.info("构建 药物名->靶点 索引...")
    


    name_to_targets = {}
    

    def add_to_index(name_raw, target):
        norm = normalize_drug_name(name_raw)
        if norm:
            if norm not in name_to_targets:
                name_to_targets[norm] = set()
            name_to_targets[norm].add(target)


    logger.info("索引标准名...")
    df_std = chembl_df[['Compound_Name', 'Target_Gene_Symbol']].dropna().drop_duplicates()
    for _, row in tqdm(df_std.iterrows(), total=len(df_std), desc="Indexing Std Names"):
        add_to_index(row['Compound_Name'], row['Target_Gene_Symbol'])
        

    logger.info("索引别名...")
    df_alt = chembl_df[['Alt_Name', 'Target_Gene_Symbol']].dropna().drop_duplicates()
    for _, row in tqdm(df_alt.iterrows(), total=len(df_alt), desc="Indexing Alt Names"):
        add_to_index(row['Alt_Name'], row['Target_Gene_Symbol'])
            
    logger.info(f"索引构建完成，共包含 {len(name_to_targets)} 个药物名称变体")
    

    mapping = {}
    matched_count = 0
    
    logger.info("开始匹配 DrugComb 药物...")
    for drug in tqdm(drugcomb_drugs, desc="Matching"):
        norm_drug = normalize_drug_name(drug)
        targets = []
        
        if not norm_drug:
            mapping[drug] = []
            continue


        if norm_drug in name_to_targets:
            targets = list(name_to_targets[norm_drug])
            matched_count += 1
        

        elif use_fuzzy_match:
            import difflib
            


            found_inclusion = False
            for db_name in name_to_targets:

                if (len(norm_drug) > 4 and norm_drug in db_name) or \
                   (len(db_name) > 4 and db_name in norm_drug):
                    targets = list(name_to_targets[db_name])
                    matched_count += 1
                    found_inclusion = True
                    logger.info(f"包含匹配: '{drug}' -> '{db_name}'")
                    break
            
            if found_inclusion:
                mapping[drug] = sorted(list(set(targets)))
                continue


            matches = difflib.get_close_matches(norm_drug, name_to_targets.keys(), n=1, cutoff=0.85)
            if matches:
                match_name = matches[0]
                targets = list(name_to_targets[match_name])
                matched_count += 1
                logger.info(f"模糊匹配: '{drug}' -> '{match_name}'")
            
        mapping[drug] = sorted(list(set(targets)))
    
    logger.info(f"匹配结果: {matched_count}/{len(drugcomb_drugs)} ({matched_count/len(drugcomb_drugs):.2%}) 药物成功找到靶点")
    
    return mapping


def generate_target_mapping(
    chembl_db_path: str,
    synergy_data_path: str,
    output_path: str,
    use_fuzzy_match: bool = True
):

    logger.info(f"加载 DrugComb 数据: {synergy_data_path}")
    if str(synergy_data_path).endswith('.csv'):
        df = pd.read_csv(synergy_data_path)
    elif str(synergy_data_path).endswith('.pkl'):
        df = pd.read_pickle(synergy_data_path)
    else:
        raise ValueError("不支持的文件格式")


    if 'drug1' in df.columns and 'drug2' in df.columns:
        all_drugs = sorted(list(set(df['drug1'].dropna().unique()) | set(df['drug2'].dropna().unique())))
    elif 'drug_row' in df.columns and 'drug_col' in df.columns:
        all_drugs = sorted(list(set(df['drug_row'].dropna().unique()) | set(df['drug_col'].dropna().unique())))
    else:
        logger.error("无法识别药物列名，尝试查找 'drug1'/'drug2' 或 'drug_row'/'drug_col'")
        return

    logger.info(f"检测到 {len(all_drugs)} 种唯一药物")
    

    chembl_df = query_chembl_database(chembl_db_path)
    

    mapping = build_drug_target_mapping(chembl_df, set(all_drugs), use_fuzzy_match)
    

    all_targets = set()
    for targets in mapping.values():
        all_targets.update(targets)
    
    sorted_targets = sorted(list(all_targets))

    target_to_id = {target: i + 1 for i, target in enumerate(sorted_targets)}
    

    drugs_with_targets = sum(1 for targets in mapping.values() if targets)
    total_targets_count = sum(len(targets) for targets in mapping.values())
    avg_targets = total_targets_count / len(mapping) if len(mapping) > 0 else 0
    
    logger.info("=" * 40)
    logger.info(f"统计信息:")
    logger.info(f" - 药物覆盖率: {drugs_with_targets}/{len(mapping)} ({drugs_with_targets/len(mapping):.2%})")
    logger.info(f" - 靶点总数 (Vocab): {len(target_to_id)}")
    logger.info(f" - 平均每药靶点数: {avg_targets:.2f} (正常范围: 10-30)")
    logger.info("=" * 40)
    gene_list = sorted(list(target_to_id.keys()))
    result = {
        "mapping": mapping,
        "target_to_id": target_to_id,
        "gene_list": gene_list
    }
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(result, f)
    
    logger.info(f"结果已保存至: {output_path}")
    

    with open(output_path.with_suffix('.report.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Total Drugs: {len(mapping)}\n")
        f.write(f"Drugs with Targets: {drugs_with_targets}\n")
        f.write(f"Total Unique Targets: {len(target_to_id)}\n\n")
        for drug, targets in sorted(mapping.items(), key=lambda x: len(x[1]), reverse=True):
            f.write(f"{drug}: {len(targets)} targets\n")
            if targets:
                f.write(f"  {', '.join(targets[:10])}...\n")


def main():
    parser = argparse.ArgumentParser(description="ChEMBL Target Extractor (SOTA Optimized)")
    parser.add_argument('--chembl_db', type=str, required=True, help='Path to chembl_xx.db')
    parser.add_argument('--synergy_data', type=str, default='data/processed/synergy_data_clean.csv')
    parser.add_argument('--output', type=str, default='data/processed/drug_targets.pkl')
    parser.add_argument('--no-fuzzy-match', action='store_true')
    
    args = parser.parse_args()
    
    generate_target_mapping(
        chembl_db_path=args.chembl_db,
        synergy_data_path=args.synergy_data,
        output_path=args.output,
        use_fuzzy_match=not args.no_fuzzy_match
    )

if __name__ == "__main__":
    main()