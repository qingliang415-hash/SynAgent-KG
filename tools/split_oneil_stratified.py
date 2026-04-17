import pandas as pd
from pathlib import Path
import logging


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def split_oneil_stratified():

    processed_dir = Path("data/processed")

    almanac_data_path = processed_dir / "synergy_data_clean.csv" 

    oneil_data_path = processed_dir / "external_test_oneil.csv" 
    

    out_dir = processed_dir / "oneil_subsets"
    

    if not almanac_data_path.exists():
        logger.error(f"❌ 找不到训练集文件: {almanac_data_path}")
        return
    if not oneil_data_path.exists():
        logger.error(f"❌ 找不到 O'Neil 测试集文件: {oneil_data_path}。请确认已运行 tools/prepare_external_oneil_v3.py")
        return

    out_dir.mkdir(parents=True, exist_ok=True)


    logger.info("📥 正在加载数据集...")
    train_df = pd.read_csv(almanac_data_path)
    oneil_df = pd.read_csv(oneil_data_path)


    train_d1 = set(train_df['drug1'].dropna().astype(str).str.strip())
    train_d2 = set(train_df['drug2'].dropna().astype(str).str.strip())
    seen_drugs = train_d1 | train_d2
    logger.info(f"🧬 ALMANAC 训练集中共提取到 {len(seen_drugs)} 种已知药物实体。")


    subset_both_seen = []
    subset_one_unseen = []
    subset_both_unseen = []

    logger.info("🔍 正在对 O'Neil 数据集执行数据泄露分层 (Leakage Stratification)...")
    for _, row in oneil_df.iterrows():
        d1 = str(row['drug1']).strip()
        d2 = str(row['drug2']).strip()
        

        seen_count = (d1 in seen_drugs) + (d2 in seen_drugs)
        
        if seen_count == 2:
            subset_both_seen.append(row)
        elif seen_count == 1:
            subset_one_unseen.append(row)
        else:
            subset_both_unseen.append(row)


    df_both = pd.DataFrame(subset_both_seen)
    df_one = pd.DataFrame(subset_one_unseen)
    df_none = pd.DataFrame(subset_both_unseen)


    paths = {
        "Subset A (Both Seen)": (df_both, out_dir / "oneil_both_seen.csv"),
        "Subset B (One Unseen)": (df_one, out_dir / "oneil_one_unseen.csv"),
        "Subset C (Both Unseen)": (df_none, out_dir / "oneil_both_unseen.csv")
    }

    total = len(oneil_df)
    logger.info("\n" + "="*65)
    logger.info("="*65)
    logger.info(f"总样本数: {total}")
    
    for name, (df_sub, path) in paths.items():
        if not df_sub.empty:

            df_sub = df_sub[oneil_df.columns]
            df_sub.to_csv(path, index=False)
            count = len(df_sub)
            logger.info(f"{name:<23}: {count:>5} 样本 ({count/total*100:>5.1f}%) -> {path.name}")
        else:
            logger.info(f"{name:<23}:     0 样本 (  0.0%) -> 无对应数据，未生成文件")
            
    logger.info("="*65)
    logger.info(f"💡 下一步: 请运行外部验证脚本，依次评估这三个子集。")

if __name__ == "__main__":
    split_oneil_stratified()
