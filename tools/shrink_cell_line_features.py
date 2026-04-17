import pickle
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def shrink_features(input_path: str, output_path: str, top_k: int = 2000):
    if not Path(input_path).exists():
        logger.error(f"输入文件不存在: {input_path}")
        return

    logger.info(f"读取原始细胞系特征: {input_path}")
    with open(input_path, 'rb') as f:
        data = pickle.load(f)
    

    ids = list(data.keys())
    features = np.array([data[i] for i in ids])
    
    logger.info(f"原始特征维度: {features.shape}")
    

    variances = np.var(features, axis=0)
    top_indices = np.argsort(variances)[-top_k:]
    

    shrunk_features = features[:, top_indices]
    

    shrunk_data = {ids[i]: shrunk_features[i] for i in range(len(ids))}
    

    shrunk_data['__selected_indices__'] = top_indices
    shrunk_data['__original_dim__'] = features.shape[1]
    
    logger.info(f"新特征维度: {shrunk_features.shape}")
    
    with open(output_path, 'wb') as f:
        pickle.dump(shrunk_data, f)
    logger.info(f"已保存筛选后的特征至: {output_path}")

if __name__ == "__main__":
    input_file = "data/processed/cell_line_features.pkl"
    output_file = "data/processed/cell_line_features_shrunk.pkl"
    shrink_features(input_file, output_file)
