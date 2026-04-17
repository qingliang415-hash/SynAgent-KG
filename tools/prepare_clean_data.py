import logging
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

DRUGCOMB_PATH = RAW_DIR / "summary_v_1_5.csv"
SAMPLE_INFO_PATH = RAW_DIR / "sample_info.csv"
EXPRESSION_PATH = RAW_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"

SYNERGY_CLEAN_PATH = PROCESSED_DIR / "synergy_data_clean.csv"
CELL_FEATURE_PATH = PROCESSED_DIR / "cell_line_features.pkl"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def normalize_name(name: str) -> str:
    import re
    if not isinstance(name, str):
        return ""
    name = name.upper()
    return re.sub(r"[^A-Z0-9]", "", name)


def build_manual_fix_map() -> Dict[str, str]:
    return {
        "7860": "786O", "A549ATCC": "A549", "NCIH23": "NCIH23", "HT29": "HT29",
        "HCT116": "HCT116", "MCF7": "MCF7", "MDAMB231": "MDAMB231",
        "U251MG": "U251MG", "U87MG": "U87MG", "SKOV3": "SKOV3", "DU145": "DU145",
        "PC3": "PC3", "A375": "A375", "SKMEL28": "SKMEL28",

        "NCI": "", "ATCC": "", "CELL": ""
    }


def build_name_to_depmap(sample_info_df: pd.DataFrame) -> Dict[str, str]:
    mapping = {}
    for _, row in sample_info_df.iterrows():
        if pd.isna(row.get("DepMap_ID")):
            continue
        dep_id = row["DepMap_ID"]

        if "stripped_cell_line_name" in row and pd.notna(row["stripped_cell_line_name"]):
            stripped = str(row["stripped_cell_line_name"]).upper()
            mapping[stripped] = dep_id

        if "CCLE_Name" in row and pd.notna(row["CCLE_Name"]):
            ccle = str(row["CCLE_Name"]).split("_")[0].upper()
            mapping[ccle] = dep_id

        if "alias" in row and pd.notna(row["alias"]):
            for alias in str(row["alias"]).split(","):
                mapping[normalize_name(alias)] = dep_id
    return mapping


def match_cell_lines(
    drugcomb_cells: pd.Series,
    name_to_depmap: Dict[str, str],
    manual_fix_map: Dict[str, str]
) -> Tuple[Dict[str, str], float, int, int]:
    drugcomb_to_depmap = {}

    unique_cells = drugcomb_cells.dropna().unique()

    for raw_name in unique_cells:
        name = str(raw_name).strip()
        norm_name = normalize_name(name)


        if norm_name in name_to_depmap:
            drugcomb_to_depmap[raw_name] = name_to_depmap[norm_name]
            continue


        found_fix = False
        for fix_k, fix_v in manual_fix_map.items():
            if fix_k in norm_name:
                fixed = norm_name.replace(fix_k, fix_v)
                if fixed in name_to_depmap:
                    drugcomb_to_depmap[raw_name] = name_to_depmap[fixed]
                    found_fix = True
                    break
        if found_fix:
            continue

    total = len(unique_cells)
    matched = len(drugcomb_to_depmap)
    rate = matched / total if total > 0 else 0.0
    return drugcomb_to_depmap, rate, matched, total


def main() -> None:
    if not DRUGCOMB_PATH.exists():
        raise FileNotFoundError(f"DrugComb 文件不存在: {DRUGCOMB_PATH}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("读取 DrugComb 原始数据: %s", DRUGCOMB_PATH)
    try:

        df = pd.read_csv(DRUGCOMB_PATH, low_memory=False)
    except Exception as e:
        logger.error(f"读取CSV失败: {e}")
        return


    rename_dict = {}
    alias_map = {
        "drug1": ["drug_row", "drugA", "Drug1"],
        "drug2": ["drug_col", "drugB", "Drug2"],
        "cell_line_name": ["cell_line_name", "cell_line", "CellLineName"],
        "synergy_loewe": ["synergy_loewe", "Loewe", "score"],
        "study_name": ["study_name", "study", "source", "Study"]
    }

    for std, aliases in alias_map.items():
        if std not in df.columns:
            for alias in aliases:
                if alias in df.columns:
                    rename_dict[alias] = std
                    break

    if rename_dict:
        df = df.rename(columns=rename_dict)
        logger.info(f"重命名列: {rename_dict}")

    logger.info(f"原始数据量: {len(df)}")


    df['synergy_loewe'] = pd.to_numeric(df['synergy_loewe'], errors='coerce')
    df = df.dropna(subset=['synergy_loewe'])

    # ==============================================================================

    # ==============================================================================


    if 'study_name' in df.columns:

        studies = df['study_name'].unique()
        almanac_names = [s for s in studies if 'ALMANAC' in str(s).upper()]

        if almanac_names:
            df = df[df['study_name'].isin(almanac_names)]
            logger.info(f"【关键】仅保留 ALMANAC 数据 ({almanac_names})。剩余: {len(df)}")
        else:
            logger.warning("未找到 ALMANAC 研究，将使用 Top 3 大规模研究。")
            top_studies = df['study_name'].value_counts().head(3).index.tolist()
            df = df[df['study_name'].isin(top_studies)]
            logger.info(f"保留 Top 3 研究: {top_studies}. 剩余: {len(df)}")


    df = df[(df['synergy_loewe'] >= -100) & (df['synergy_loewe'] <= 100)]


    significant_threshold = 10.0


    d1_stats = df.groupby('drug1')['synergy_loewe'].agg(['min', 'max'])
    active_d1 = d1_stats[(d1_stats['max'] > significant_threshold) | (d1_stats['min'] < -significant_threshold)].index


    d2_stats = df.groupby('drug2')['synergy_loewe'].agg(['min', 'max'])
    active_d2 = d2_stats[(d2_stats['max'] > significant_threshold) | (d2_stats['min'] < -significant_threshold)].index

    before_len = len(df)
    df = df[df['drug1'].isin(active_d1) & df['drug2'].isin(active_d2)]
    logger.info(f"【关键】活性药物筛选 (Abs(Score) > {significant_threshold}): {before_len} -> {len(df)}")

    if len(df) < 1000:
        logger.warning("警告：经过严格筛选后数据量过少 (<1000)，可能导致训练失败。请检查原始数据质量。")

    # ==============================================================================


    if not SAMPLE_INFO_PATH.exists() or not EXPRESSION_PATH.exists():
        logger.error("缺少样本信息或表达数据，无法继续。")
        return

    logger.info("读取样本信息: %s", SAMPLE_INFO_PATH)
    sample_info_df = pd.read_csv(SAMPLE_INFO_PATH)
    name_to_depmap = build_name_to_depmap(sample_info_df)
    manual_fix_map = build_manual_fix_map()

    mapping, rate, matched, total = match_cell_lines(df["cell_line_name"], name_to_depmap, manual_fix_map)
    logger.info("细胞系匹配完成: %.2f%%", rate * 100.0)


    logger.info("读取表达矩阵...")
    expression_df = pd.read_csv(EXPRESSION_PATH, index_col=0)
    depmap_ids_with_expr = set(expression_df.index.astype(str))


    df['depmap_id'] = df['cell_line_name'].apply(lambda x: mapping.get(str(x).strip()))
    df = df.dropna(subset=['depmap_id'])
    df = df[df['depmap_id'].isin(depmap_ids_with_expr)]

    clean_df = df[["drug1", "drug2", "depmap_id", "synergy_loewe"]].rename(columns={"depmap_id": "cell_line_id"})

    logger.info(f"最终数据集大小: {len(clean_df)}")
    clean_df.to_csv(SYNERGY_CLEAN_PATH, index=False)


    used_cells = clean_df["cell_line_id"].unique()
    features = {}


    common_cells = [c for c in used_cells if c in expression_df.index]
    if not common_cells:
        logger.error("没有找到匹配的细胞系表达数据！")
        return

    sub_expr = expression_df.loc[common_cells]


    logger.info("筛选高方差基因 (Top 2000)...")
    gene_vars = sub_expr.var(axis=0)
    top_genes = gene_vars.nlargest(2000).index
    sub_expr = sub_expr[top_genes]


    logger.info("执行 Z-score 标准化...")
    mean = sub_expr.mean(axis=0)
    std = sub_expr.std(axis=0) + 1e-6
    sub_expr_norm = (sub_expr - mean) / std

    for cid, row in sub_expr_norm.iterrows():
        features[cid] = row.values.astype(np.float32)

    with open(CELL_FEATURE_PATH, "wb") as f:
        pickle.dump(features, f)

    logger.info("SOTA 数据预处理完成。")
    logger.info(f"  - Clean Data: {SYNERGY_CLEAN_PATH}")
    logger.info(f"  - Cell Features: {CELL_FEATURE_PATH}")


if __name__ == "__main__":
    main()
