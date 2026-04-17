import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


DEFAULT_MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
EMBEDDING_DIM = 768


DATA_PATH = ROOT_DIR / "data" / "processed" / "cleaned_data.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "semantic_embeddings.pkl"
CHECKPOINT_PATH = ROOT_DIR / "data" / "processed" / "semantic_embeddings_checkpoint.pkl"


def create_drug_text(drug_name: str) -> str:

    return f"Drug: {drug_name}"


def extract_embeddings(
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
    checkpoint_every: int = 50,
    device: Optional[str] = None,
    resume: bool = True
) -> Dict[str, np.ndarray]:

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"使用设备: {device}")
    

    logger.info(f"正在加载模型: {model_name} ...")
    logger.info("提示：首次运行会自动从 HuggingFace 下载模型（约 420MB），请耐心等待...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model = model.to(device)
        model.eval()
        logger.info(f"✅ 模型加载成功！输出维度: {model.config.hidden_size}")
    except Exception as e:
        logger.error(f"❌ 模型加载失败: {e}")
        logger.error("请检查：")
        logger.error("  1. 网络连接（首次下载需要）")
        logger.error("  2. 是否安装了 transformers: pip install transformers")
        logger.error("  3. 模型名称是否正确")
        raise
    

    if not DATA_PATH.exists():
        logger.error(f"❌ 数据文件不存在: {DATA_PATH}")
        logger.error("请先运行 src/data/preprocess_data.py 生成 cleaned_data.csv")
        raise FileNotFoundError(f"数据文件不存在: {DATA_PATH}")
    
    logger.info(f"正在读取数据: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    

    all_drugs = set()
    if 'drug1' in df.columns:
        all_drugs.update(df['drug1'].dropna().unique())
    if 'drug2' in df.columns:
        all_drugs.update(df['drug2'].dropna().unique())
    

    all_drugs = {
        d for d in all_drugs 
        if pd.notna(d) and str(d).strip() 
        and str(d).upper() not in ['NULL', 'NAN', 'NONE', '']
    }
    all_drugs = sorted(list(all_drugs))
    logger.info(f"发现 {len(all_drugs)} 个唯一药物")
    

    embeddings: Dict[str, np.ndarray] = {}
    start_idx = 0
    
    if resume and OUTPUT_PATH.exists():
        try:
            with open(OUTPUT_PATH, 'rb') as f:
                embeddings = pickle.load(f)
            logger.info(f"✅ 加载已有embedding: {len(embeddings)} 个药物")
        except Exception as e:
            logger.warning(f"加载已有embedding失败: {e}，将重新提取")
    

    if not embeddings and resume and CHECKPOINT_PATH.exists():
        try:
            with open(CHECKPOINT_PATH, 'rb') as f:
                embeddings = pickle.load(f)
            logger.info(f"✅ 从checkpoint恢复: {len(embeddings)} 个药物")
        except Exception as e:
            logger.warning(f"从checkpoint恢复失败: {e}")
    

    missing_drugs = [d for d in all_drugs if d not in embeddings]
    logger.info(f"需要提取 {len(missing_drugs)} 个药物的embedding")
    
    if not missing_drugs:
        logger.info("✅ 所有药物已提取完成！")
        return embeddings
    

    success_count = len(embeddings)
    drug_list = missing_drugs
    
    logger.info(f"开始批量提取（批大小: {batch_size}）...")
    
    with torch.no_grad():
        for i in tqdm(range(0, len(drug_list), batch_size), desc="提取语义特征"):
            batch_drugs = drug_list[i:i+batch_size]
            

            batch_texts = [create_drug_text(drug) for drug in batch_drugs]
            
            # Tokenize
            try:
                inputs = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=128
                ).to(device)
                

                outputs = model(**inputs)
                

                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                

                for drug_name, emb in zip(batch_drugs, batch_embeddings):
                    embeddings[drug_name] = emb.astype(np.float32)
                    success_count += 1
                

                if success_count > 0 and success_count % checkpoint_every == 0:
                    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

                    with open(CHECKPOINT_PATH, 'wb') as f:
                        pickle.dump(embeddings, f)
                    logger.info(f"💾 Checkpoint已保存: {CHECKPOINT_PATH} (已提取 {success_count}/{len(all_drugs)})")
                    
            except Exception as e:
                logger.error(f"处理批次失败 (索引 {i}-{i+len(batch_drugs)-1}): {e}")

                continue
    

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'wb') as f:
        pickle.dump(embeddings, f)
    logger.info(f"✅ 最终结果已保存: {OUTPUT_PATH} (共 {len(embeddings)} 个药物)")
    

    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
        logger.info("已清理checkpoint文件")
    

    sample_drug = list(embeddings.keys())[0]
    sample_emb = embeddings[sample_drug]
    logger.info(f"✅ 提取完成！")
    logger.info(f"   - 总药物数: {len(embeddings)}")
    logger.info(f"   - Embedding维度: {sample_emb.shape[0]} (期望: {EMBEDDING_DIM})")
    logger.info(f"   - 示例药物: {sample_drug}")
    logger.info(f"   - 示例向量前5维: {sample_emb[:5]}")
    
    if sample_emb.shape[0] != EMBEDDING_DIM:
        logger.warning(f"⚠️ 维度不匹配！期望 {EMBEDDING_DIM}，实际 {sample_emb.shape[0]}")
        logger.warning("请检查模型配置或更新 configs/default.yaml 中的 semantic_dim")
    
    return embeddings


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="使用本地生物医学预训练模型提取药物语义特征")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"HuggingFace 模型名称（默认: {DEFAULT_MODEL_NAME}）"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="批处理大小（默认: 64，显存不足时可减小）"
    )
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=50,
        help="每成功提取多少个药物保存一次checkpoint（默认: 50）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=['cuda', 'cpu'],
        help="设备（默认: 自动选择）"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="不从已有文件恢复，重新提取所有药物"
    )
    
    args = parser.parse_args()
    
    try:
        embeddings = extract_embeddings(
            model_name=args.model,
            batch_size=args.batch_size,
            checkpoint_every=args.checkpoint_every,
            device=args.device,
            resume=not args.no_resume
        )
        
        logger.info("=" * 60)
        logger.info("🎉 语义特征提取完成！")
        logger.info(f"📁 输出文件: {OUTPUT_PATH}")
        logger.info(f"📊 总药物数: {len(embeddings)}")
        logger.info("=" * 60)
        logger.info("")
        logger.info("⚠️  重要提示：")
        logger.info("   1. 请更新 configs/default.yaml 中的 semantic_dim 为 768")
        logger.info("   2. 请更新 src/models/semantic_tower.py 中的 input_dim 映射")
        logger.info("   3. 重新训练模型以使用新的语义特征")
        
    except KeyboardInterrupt:
        logger.warning("\n⚠️  收到中断信号 (Ctrl+C)，正在保存当前进度...")
        if CHECKPOINT_PATH.exists():
            logger.info(f"✅ 进度已保存到: {CHECKPOINT_PATH}")
            logger.info("   可以重新运行命令继续提取剩余的药物")
        else:
            logger.warning("❌ 未能保存进度，可能需要重新开始")
    except Exception as e:
        logger.error(f"❌ 提取过程出错: {e}")
        raise


if __name__ == "__main__":
    main()
