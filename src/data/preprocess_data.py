import logging
import pickle
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pubchempy as pcp
from sklearn.model_selection import KFold

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RAW_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
PROCESSED_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "processed"


def load_raw_data() -> pd.DataFrame:
    data_path = RAW_DATA_DIR / "summary_v_1_5.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"数据文件不存在: {data_path}")

    logger.info(f"加载数据: {data_path}")

    df = pd.read_csv(data_path, low_memory=False)


    df = df.replace('NULL', np.nan)
    df = df.replace('\\N', np.nan)


    if 'drug_row' in df.columns and 'drug_col' in df.columns:
        df = df.rename(columns={'drug_row': 'drug1', 'drug_col': 'drug2'})

    logger.info(f"原始数据形状: {df.shape}")
    logger.info(f"列名: {df.columns.tolist()}")
    return df


def clean_drug_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    name = name.strip()
    if not name:
        return ""


    name = re.sub(r"\s*\(.*?\)", "", name).strip()


    salts = [
        "hydrochloride", "dihydrochloride", "monohydrate", "phosphate",
        "sodium", "potassium", "calcium", "sulfate", "nitrate",
        "hydrochlorid", "hcl", "acetate", "maleate", "tartrate"
    ]
    for salt in salts:
        if name.lower().endswith(salt):
            name = re.sub(f"{salt}$", "", name, flags=re.IGNORECASE).strip()
            break

    return name



def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("开始数据清洗...")


    df['synergy_loewe'] = pd.to_numeric(df['synergy_loewe'], errors='coerce')
    initial_size = len(df)
    df = df.dropna(subset=['synergy_loewe'])
    logger.info(f"移除Loewe Score缺失: {initial_size - len(df)} 条")

    if 'drug1' in df.columns and 'drug2' in df.columns:
        df = df.dropna(subset=['drug1', 'drug2'])
        df = df[~df['drug1'].astype(str).str.upper().isin(['NULL', 'NAN', 'NONE'])]
        df = df[~df['drug2'].astype(str).str.upper().isin(['NULL', 'NAN', 'NONE'])]
    else:
        logger.warning("未找到drug1和drug2列，跳过单药数据过滤")
        return df


    logger.info("标准化药物顺序 (A+B vs B+A)...")


    d1 = df['drug1'].values
    d2 = df['drug2'].values


    mask = d1 > d2
    new_d1 = np.where(mask, d2, d1)
    new_d2 = np.where(mask, d1, d2)

    df['drug1'] = new_d1
    df['drug2'] = new_d2


    logger.info("聚合重复实验数据 (取平均值)...")

    group_cols = ['drug1', 'drug2', 'cell_line_name']


    if 'cell_line_name' not in df.columns:
        group_cols = ['drug1', 'drug2']
        logger.warning("未找到 cell_line_name 列，将跨细胞系聚合数据（可能导致高方差）")


    agg_rules = {
        'synergy_loewe': 'mean',
        'study_name': 'first',

        'tissue_name': 'first' if 'tissue_name' in df.columns else None
    }

    agg_rules = {k: v for k, v in agg_rules.items() if v is not None}

    before_agg = len(df)


    df_agg = df.groupby(group_cols, as_index=False).agg(agg_rules)


    # df_std = df.groupby(group_cols)['synergy_loewe'].std().reset_index(name='std_dev')

    logger.info(f"数据聚合完成: 从 {before_agg} 条合并为 {len(df_agg)} 条唯一组合")
    logger.info(f"清洗后最终数据形状: {df_agg.shape}")

    return df_agg


def fetch_smiles(drug_name: str, max_retries: int = 3) -> Optional[str]:
    if pd.isna(drug_name) or str(drug_name).upper() in ['NULL', 'NAN', 'NONE', '']:
        return None

    drug_name = str(drug_name).strip()
    if not drug_name:
        return None


    cleaned_name = clean_drug_name(drug_name)

    for attempt in range(max_retries):
        try:

            props = pcp.get_properties(
                ['IsomericSMILES', 'CanonicalSMILES'],
                drug_name, 'name'
            )
            if props:
                item = props[0] or {}
                smiles = (
                    item.get('SMILES')
                    or item.get('ConnectivitySMILES')
                )
                if smiles:
                    return smiles


            if cleaned_name and cleaned_name != drug_name:
                props = pcp.get_properties(
                    ['IsomericSMILES', 'CanonicalSMILES'],
                    cleaned_name, 'name'
                )
                if props:
                    item = props[0] or {}
                    smiles = (
                        item.get('SMILES')
                        or item.get('ConnectivitySMILES')
                    )
                    if smiles:
                        return smiles


            return None
        except Exception as e:
            error_msg = str(e)

            if any(code in error_msg for code in ["503", "429", "Busy"]):
                wait_time = (attempt + 1) * 2  # 2s, 4s, 6s...
                logger.warning(f"PubChem限流/忙 (尝试 {attempt+1}/{max_retries})，等待 {wait_time}s 后重试: {drug_name}")
                time.sleep(wait_time)
                continue
            logger.info(f"获取 {drug_name} 的SMILES失败: {e}")
            time.sleep(1)
            continue
    return None


def mark_structure_availability(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    logger.info("开始标记结构信息...")

    smiles_path = PROCESSED_DATA_DIR / "drug_smiles_map.pkl"


    existing_smiles: Dict[str, str] = {}
    if smiles_path.exists():
        try:
            with open(smiles_path, "rb") as f:
                existing_smiles = pickle.load(f)
            logger.info("加载已有SMILES映射: %s (共 %d 个)", smiles_path, len(existing_smiles))
        except Exception as e:
            logger.warning("读取已有SMILES映射失败，将重新获取: %s", e)


    all_drugs = set()
    if 'drug1' in df.columns:

        drug1_valid = df['drug1'].dropna()
        drug1_valid = drug1_valid[drug1_valid.astype(str).str.upper() != 'NULL']
        all_drugs.update(drug1_valid.unique())
    if 'drug2' in df.columns:
        drug2_valid = df['drug2'].dropna()
        drug2_valid = drug2_valid[drug2_valid.astype(str).str.upper() != 'NULL']
        all_drugs.update(drug2_valid.unique())


    all_drugs = {d for d in all_drugs if pd.notna(d) and str(d).strip() and str(d).upper() not in ['NULL', 'NAN', 'NONE']}


    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    drug_list_path = PROCESSED_DATA_DIR / "drug_list.csv"
    pd.DataFrame(sorted(all_drugs), columns=["drug_name"]).to_csv(drug_list_path, index=False)
    logger.info("已保存唯一药物列表: %s (共 %d 个)", drug_list_path, len(all_drugs))

    logger.info(f"发现 {len(all_drugs)} 个唯一药物")

    drug_to_smiles: Dict[str, str] = dict(existing_smiles)
    drug_has_structure: Dict[str, bool] = {k: True for k in existing_smiles.keys()}


    logger.info("开始并发获取SMILES (加速版)...")
    from tqdm import tqdm

    def process_drug(drug_name):
        return drug_name, fetch_smiles(drug_name)


    pending_drugs = [d for d in all_drugs if d not in drug_to_smiles]
    logger.info("待获取SMILES的药物数: %d / %d", len(pending_drugs), len(all_drugs))

    success_cnt = len(drug_to_smiles)
    checkpoint_every = 50


    def process_drug_safe(drug_name):
        time.sleep(random.uniform(0.5, 1.0))
        return process_drug(drug_name)

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(process_drug_safe, drug): drug for drug in pending_drugs}
        for idx, future in enumerate(tqdm(as_completed(futures), total=len(pending_drugs), desc="获取SMILES"), 1):
            drug, smiles = future.result()
            if smiles:
                drug_to_smiles[drug] = smiles
                drug_has_structure[drug] = True
                success_cnt += 1
                logger.info("获取SMILES成功: %s", drug)
            else:
                drug_has_structure[drug] = False


            if success_cnt > 0 and success_cnt % checkpoint_every == 0:
                PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
                tmp_path = PROCESSED_DATA_DIR / "drug_smiles_map_checkpoint.pkl"
                with open(tmp_path, "wb") as f:
                    pickle.dump(drug_to_smiles, f)
                logger.info("Checkpoint已保存: %s (成功获取 %d 个)", tmp_path, success_cnt)


    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


    if len(drug_to_smiles) == 0:
        tmp_path = PROCESSED_DATA_DIR / "drug_smiles_map_checkpoint.pkl"
        if tmp_path.exists():
            try:
                with open(tmp_path, "rb") as f:
                    ckpt = pickle.load(f)
                if ckpt:
                    drug_to_smiles = ckpt
                    logger.warning("主过程未获取到SMILES，使用checkpoint作为降级，数量: %d", len(drug_to_smiles))
            except Exception as e:
                logger.warning("读取checkpoint失败，无法降级: %s", e)

    if len(drug_to_smiles) == 0:
        logger.error("未能获取到任何SMILES，可能网络不可用或PubChem受限。保留现有文件，建议检查网络后重试。")

    else:
        with open(smiles_path, 'wb') as f:
            pickle.dump(drug_to_smiles, f)
        logger.info(f"SMILES映射已保存: {smiles_path} (共 {len(drug_to_smiles)} 个)")


    if 'drug1' in df.columns:
        df['drug1_has_structure'] = df['drug1'].map(drug_has_structure).fillna(False)
    else:
        df['drug1_has_structure'] = False

    if 'drug2' in df.columns:
        df['drug2_has_structure'] = df['drug2'].map(drug_has_structure).fillna(False)
    else:
        df['drug2_has_structure'] = False

    df['has_structure'] = df['drug1_has_structure'] & df['drug2_has_structure']

    structure_count = df['has_structure'].sum()
    logger.info(f"有结构信息的组合: {structure_count} ({structure_count/len(df)*100:.1f}%)")

    return df, drug_to_smiles


def create_cold_start_split(
    df: pd.DataFrame,
    test_ratio: float = 0.1,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("创建冷启动验证集...")

    np.random.seed(random_state)


    all_drugs = set()
    if 'drug1' in df.columns:
        drug1_valid = df['drug1'].dropna()
        drug1_valid = drug1_valid[drug1_valid.astype(str).str.upper() != 'NULL']
        all_drugs.update(drug1_valid.unique())
    if 'drug2' in df.columns:
        drug2_valid = df['drug2'].dropna()
        drug2_valid = drug2_valid[drug2_valid.astype(str).str.upper() != 'NULL']
        all_drugs.update(drug2_valid.unique())


    all_drugs = {d for d in all_drugs if pd.notna(d) and str(d).strip() and str(d).upper() not in ['NULL', 'NAN', 'NONE']}
    all_drugs = list(all_drugs)

    if len(all_drugs) == 0:
        raise ValueError("未找到有效的药物名称")

    n_test_drugs = max(1, int(len(all_drugs) * test_ratio))
    test_drugs = set(np.random.choice(all_drugs, n_test_drugs, replace=False))

    logger.info(f"测试集药物数量: {len(test_drugs)} / {len(all_drugs)}")


    if 'drug1' in df.columns and 'drug2' in df.columns:
        test_mask = (
            df['drug1'].isin(test_drugs) | df['drug2'].isin(test_drugs)
        )
    else:
        raise ValueError("数据中缺少drug1或drug2列")

    test_df = df[test_mask].copy()
    train_df = df[~test_mask].copy()

    logger.info(f"训练集: {len(train_df)} 条, 测试集: {len(test_df)} 条")

    return train_df, test_df


def create_kfold_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    logger.info(f"创建 {n_splits} 折交叉验证划分...")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = {}

    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        splits[fold] = (train_idx, val_idx)
        logger.info(f"Fold {fold}: 训练 {len(train_idx)}, 验证 {len(val_idx)}")

    return splits


def main():

    df = load_raw_data()
    df = clean_data(df)


    df, drug_smiles_map = mark_structure_availability(df)


    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / "cleaned_data.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"清洗后数据已保存: {output_path}")


    train_df, test_df = create_cold_start_split(df, test_ratio=0.1, random_state=42)
    train_df.to_csv(PROCESSED_DATA_DIR / "train_cold_start.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test_cold_start.csv", index=False)


    kfold_splits = create_kfold_splits(df, n_splits=5)
    with open(PROCESSED_DATA_DIR / "kfold_splits.pkl", 'wb') as f:
        pickle.dump(kfold_splits, f)

    logger.info("数据预处理完成！")


if __name__ == "__main__":
    main()
