import pickle
import numpy as np
import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent))

def inspect():
    path = Path("data/processed/semantic_embeddings.pkl")
    print(f"正在检查: {path}")
    
    if not path.exists():
        print(f"错误: 文件不存在 {path}")
        return

    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    keys = list(data.keys())
    print(f"加载了 {len(keys)} 个药物")
    
    if len(keys) == 0:
        print("错误: 字典为空")
        return


    vecs = np.array([data[k] for k in keys])
    print(f"向量维度: {vecs.shape}")


    if np.allclose(vecs, 0):
        print("❌ 警告：所有向量全为 0！特征生成失败。")
        return


    variances = np.var(vecs, axis=0)
    avg_var = np.mean(variances)
    print(f"平均维度方差: {avg_var:.6f}")
    if avg_var < 1e-6:
        print("❌ 警告：所有向量几乎完全相同！(Low Variance)")


    norms = np.linalg.norm(vecs, axis=1, keepdims=True)

    norms[norms == 0] = 1.0
    norm_vecs = vecs / norms
    

    if len(vecs) > 1000:
        indices = np.random.choice(len(vecs), 1000, replace=False)
        sample_vecs = norm_vecs[indices]
    else:
        sample_vecs = norm_vecs

    sim_matrix = np.dot(sample_vecs, sample_vecs.T)

    np.fill_diagonal(sim_matrix, np.nan)
    avg_sim = np.nanmean(sim_matrix)
    max_sim = np.nanmax(sim_matrix)
    min_sim = np.nanmin(sim_matrix)

    print(f"平均余弦相似度: {avg_sim:.4f}")
    print(f"最大相似度: {max_sim:.4f}")
    print(f"最小相似度: {min_sim:.4f}")
    
    if avg_sim > 0.98:
        print("❌ 警告：所有药物向量极其相似！可能是哈希冲突或Prompt无效。")
    elif avg_sim < 0.1:
        print("⚠️ 注意：向量相似度极低，可能缺乏共性。")
    else:
        print("✅ 特征分布看起来正常。")


    if np.isnan(vecs).any():
        print("❌ 警告：发现 NaN 值！")

if __name__ == "__main__":
    inspect()
