import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import KFold
import logging
import argparse
import shutil

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_kfold_splits(
    source_file: str = "data/processed/synergy_data_clean.csv",
    output_root: str = "data/processed/kfold",
    mode: str = "cold_start",
    n_splits: int = 10,
    seed: int = 42
):
    source_path = Path(source_file)
    if not source_path.exists():
        raise FileNotFoundError(f"源文件不存在: {source_path}")

    df = pd.read_csv(source_path)
    logger.info(f"加载数据: {len(df)} 条样本, 模式: {mode}, Fold数: {n_splits}")
    

    required_cols = ["drug1", "drug2", "cell_line_id", "synergy_loewe"]
    df = df.dropna(subset=required_cols)
    
    output_base = Path(output_root) / mode
    if output_base.exists():
        logger.warning(f"清理旧目录: {output_base}")
        shutil.rmtree(output_base)
    output_base.mkdir(parents=True, exist_ok=True)

    if mode == "random":

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(df)):
            save_fold(df, train_idx, test_idx, output_base, fold)

    elif mode == "cold_start":


        all_drugs = sorted(list(set(df['drug1']) | set(df['drug2'])))
        all_drugs = np.array(all_drugs)
        logger.info(f"唯一药物总数: {len(all_drugs)}")
        

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        
        for fold, (train_drugs_idx, test_drugs_idx) in enumerate(kf.split(all_drugs)):

            train_drugs_set = set(all_drugs[train_drugs_idx])
            # test_drugs_set = set(all_drugs[test_drugs_idx]) 
            


            train_mask = df.apply(
                lambda row: row['drug1'] in train_drugs_set and row['drug2'] in train_drugs_set, 
                axis=1
            )
            


            train_indices = df.index[train_mask]
            test_indices = df.index[~train_mask]
            
            save_fold(df, train_indices, test_indices, output_base, fold)
    
    else:
        raise ValueError(f"不支持的模式: {mode}")

def save_fold(df, train_idx, test_idx, output_base, fold):
    fold_dir = output_base / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    
    train_df = df.loc[train_idx]
    test_df = df.loc[test_idx]
    


    train_df.to_csv(fold_dir / "train_cold_start.csv", index=False)
    test_df.to_csv(fold_dir / "test_cold_start.csv", index=False)
    
    logger.info(f"[Fold {fold}] Train: {len(train_df)}, Test: {len(test_df)} -> {fold_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="cold_start", choices=["random", "cold_start"])
    parser.add_argument("--k", type=int, default=10, help="Folds number")
    args = parser.parse_args()
    
    create_kfold_splits(mode=args.mode, n_splits=args.k)