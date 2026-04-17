import sys
from pathlib import Path
import logging
import pickle
import pandas as pd
import numpy as np
import pubchempy as pcp
from tqdm import tqdm


current_file = Path(__file__).resolve()
project_root = current_file.parents[2]


if str(project_root) not in sys.path:
    sys.path.append(str(project_root))
    print(f"DEBUG: 已将项目根目录加入路径: {project_root}")

try:
    from tools.prepare_clean_data import build_name_to_depmap, build_manual_fix_map, match_cell_lines
except ImportError as e:
    print("❌ 导入失败，请检查 tools/prepare_clean_data.py 是否存在。")
    print(f"当前 sys.path: {sys.path}")
    raise e


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


ROOT_DIR = Path("data")
RAW_DIR = ROOT_DIR / "raw"
PROCESSED_DIR = ROOT_DIR / "processed"


DRUGCOMB_PATH = RAW_DIR / "summary_v_1_5.csv"
SAMPLE_INFO_PATH = RAW_DIR / "sample_info.csv"
EXPRESSION_PATH = RAW_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
SHRUNK_FEATURE_PATH = PROCESSED_DIR / "cell_line_features_shrunk.pkl"
TRAIN_SMILES_MAP_PATH = PROCESSED_DIR / "drug_smiles_map.pkl"


EXTERNAL_DATA_PATH = PROCESSED_DIR / "external_test_oneil.csv"
EXTERNAL_CELL_FEATURE_PATH = PROCESSED_DIR / "cell_line_features_oneil_aligned.pkl" 
EXTERNAL_SMILES_MAP_PATH = PROCESSED_DIR / "drug_smiles_map_oneil.pkl"

def fetch_smiles_from_pubchem(drug_name):
    try:
        comps = pcp.get_compounds(drug_name, 'name')
        if comps: return comps[0].isomeric_smiles
    except:
        return None
    return None

def main():
    if not DRUGCOMB_PATH.exists():
        logger.error(f"找不到原始数据: {DRUGCOMB_PATH}")
        return


    logger.info(">>> [1/5] 读取并筛选 O'Neil 数据...")
    df = pd.read_csv(DRUGCOMB_PATH, low_memory=False)
    df = df[df['study_name'].str.upper().str.contains("ONEIL")]
    
    rename_dict = {
        "drug_row": "drug1", "drug_col": "drug2", 
        "cell_line_name": "cell_line_name", 
        "synergy_loewe": "synergy_loewe"
    }
    df = df.rename(columns={k:v for k,v in rename_dict.items() if k in df.columns})
    df = df.dropna(subset=['synergy_loewe'])
    logger.info(f"O'Neil 原始样本数: {len(df)}")


    logger.info(">>> [2/5] 映射细胞系 ID...")
    sample_info_df = pd.read_csv(SAMPLE_INFO_PATH)
    name_to_depmap = build_name_to_depmap(sample_info_df)
    manual_fix_map = build_manual_fix_map()
    mapping, _, _, _ = match_cell_lines(df["cell_line_name"], name_to_depmap, manual_fix_map)
    
    df['cell_line_id'] = df['cell_line_name'].apply(lambda x: mapping.get(str(x).strip()))
    df = df.dropna(subset=['cell_line_id'])
    logger.info(f"映射后样本数: {len(df)}")


    logger.info(">>> [3/5] 生成细胞系特征 (对齐 + Z-Score)...")
    

    with open(SHRUNK_FEATURE_PATH, 'rb') as f:
        shrunk_data = pickle.load(f)
    selected_indices = shrunk_data['__selected_indices__']
    

    expression_df = pd.read_csv(EXPRESSION_PATH)

    if 'DepMap_ID' in expression_df.columns:
        expression_df = expression_df.set_index('DepMap_ID')
    else:
        expression_df = expression_df.set_index(expression_df.columns[0])
    

    df = df[df['cell_line_id'].isin(expression_df.index)]
    unique_cells = df['cell_line_id'].unique()
    
    oneil_features = {}
    for cell_id in tqdm(unique_cells, desc="Aligning Features"):

        full_feat = expression_df.loc[cell_id].values

        aligned_feat = full_feat[selected_indices]

        mean = np.mean(aligned_feat)
        std = np.std(aligned_feat) + 1e-8
        norm_feat = (aligned_feat - mean) / std
        
        oneil_features[cell_id] = norm_feat.astype(np.float32)


    with open(EXTERNAL_CELL_FEATURE_PATH, 'wb') as f:
        pickle.dump(oneil_features, f)
    logger.info(f"✅ O'Neil 特征已保存: {EXTERNAL_CELL_FEATURE_PATH}")


    logger.info(">>> [4/5] 检查药物 SMILES (生成新字典)...")
    

    with open(TRAIN_SMILES_MAP_PATH, "rb") as f:
        train_smiles_map = pickle.load(f)
    

    oneil_drugs = set(df['drug1']) | set(df['drug2'])
    


    oneil_smiles_map = {}
    missing_drugs = []
    
    for drug in oneil_drugs:
        if drug in train_smiles_map:
            oneil_smiles_map[drug] = train_smiles_map[drug]
        else:
            missing_drugs.append(drug)
    

    if missing_drugs:
        logger.info(f"发现 {len(missing_drugs)} 个新药物，正在 PubChem 查询...")
        for drug in tqdm(missing_drugs):
            s = fetch_smiles_from_pubchem(drug)
            if s:
                oneil_smiles_map[drug] = s
            else:
                logger.warning(f"无法找到药物 SMILES: {drug}")
    

    with open(EXTERNAL_SMILES_MAP_PATH, 'wb') as f:
        pickle.dump(oneil_smiles_map, f)
    logger.info(f"✅ O'Neil 专用 SMILES 字典已保存: {EXTERNAL_SMILES_MAP_PATH}")
    logger.info(f"   (包含了 {len(oneil_smiles_map)} 个药物，未修改原始 drug_smiles_map.pkl)")


    logger.info(">>> [5/5] 保存最终 CSV...")
    


    df = df[df['drug1'].isin(oneil_smiles_map) & df['drug2'].isin(oneil_smiles_map)]
    

    cols = ['drug1', 'drug2', 'cell_line_id', 'synergy_loewe']
    


    
    df[cols].to_csv(EXTERNAL_DATA_PATH, index=False)
    
    logger.info(f"✅ 最终 CSV 已保存: {EXTERNAL_DATA_PATH}")
    logger.info(f"样本数: {len(df)}")
    logger.info("------------------------------------------------")
    logger.info("下一步操作建议:")
    logger.info("1. 运行 augment_oneil_drugs.py (需修改以读取 drug_smiles_map_oneil.pkl)")
    logger.info("2. 运行 inference_oneil.py")

if __name__ == "__main__":
    main()