import sys
from pathlib import Path
import logging
import yaml
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from tqdm import tqdm
import pickle
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

try:
    from chemicalx.models import DeepSynergy
except ImportError:
    raise ImportError(
        "ChemicalX 库未安装。请运行: pip install chemicalx\n"
        "如果安装失败，请参考: https://chemicalx.readthedocs.io/"
    )

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DrugCombDataset(Dataset):
    
    def __init__(self, df, drug_features, cell_features):
        self.df = df.reset_index(drop=True)
        self.drug_features = drug_features
        self.cell_features = cell_features
        

        self.target_mean = self.df['synergy_loewe'].mean()
        self.target_std = self.df['synergy_loewe'].std()
        logger.info(f"目标值统计: mean={self.target_mean:.4f}, std={self.target_std:.4f}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        drug1 = row['drug1']
        drug2 = row['drug2']
        cell_id = str(row['cell_line_id'])
        synergy = row['synergy_loewe']
        

        normalized_synergy = (synergy - self.target_mean) / (self.target_std + 1e-6)
        

        fp1 = self.drug_features.get(drug1, np.zeros(2048, dtype=np.float32))
        fp2 = self.drug_features.get(drug2, np.zeros(2048, dtype=np.float32))
        cell_feat = self.cell_features.get(cell_id, np.zeros(len(list(self.cell_features.values())[0]), dtype=np.float32))
        
        return {
            'drug1_features': torch.tensor(fp1, dtype=torch.float32),
            'drug2_features': torch.tensor(fp2, dtype=torch.float32),
            'context_features': torch.tensor(cell_feat, dtype=torch.float32),
            'label': torch.tensor(normalized_synergy, dtype=torch.float32),
            'raw_label': torch.tensor(synergy, dtype=torch.float32)
        }


def collate_fn(batch):
    return {
        'drug1_features': torch.stack([b['drug1_features'] for b in batch]),
        'drug2_features': torch.stack([b['drug2_features'] for b in batch]),
        'context_features': torch.stack([b['context_features'] for b in batch]),
        'label': torch.stack([b['label'] for b in batch]),
        'raw_label': torch.stack([b['raw_label'] for b in batch])
    }


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    num_batches = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        optimizer.zero_grad()
        


        drug1_features = batch['drug1_features'].to(device)
        drug2_features = batch['drug2_features'].to(device)
        context_features = batch['context_features'].to(device)
        labels = batch['label'].to(device)
        
        preds = model(drug1_features, drug2_features, context_features)
        
        loss = criterion(preds.squeeze(), labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def evaluate(model, dataloader, device, target_mean, target_std):
    model.eval()
    all_preds = []
    all_raw_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            drug1_features = batch['drug1_features'].to(device)
            drug2_features = batch['drug2_features'].to(device)
            context_features = batch['context_features'].to(device)
            raw_labels = batch['raw_label'].to(device)
            
            preds = model(drug1_features, drug2_features, context_features)
            
            all_preds.append(preds.cpu().numpy())
            all_raw_labels.append(raw_labels.cpu().numpy())
    

    all_preds = np.concatenate(all_preds).flatten()
    all_preds_denorm = all_preds * target_std + target_mean
    
    all_raw_labels = np.concatenate(all_raw_labels).flatten()
    

    mse = mean_squared_error(all_raw_labels, all_preds_denorm)
    mae = mean_absolute_error(all_raw_labels, all_preds_denorm)
    rmse = np.sqrt(mse)
    
    try:
        pcc, p_value = pearsonr(all_raw_labels, all_preds_denorm)
    except:
        pcc, p_value = 0.0, 1.0
    
    return {
        'MSE': mse,
        'MAE': mae,
        'RMSE': rmse,
        'PCC': pcc,
        'PCC_p_value': p_value
    }


def main():
    parser = argparse.ArgumentParser(description='使用 ChemicalX 训练 DeepSynergy 模型')
    parser.add_argument('--config', type=str, default='configs/baseline_config_paper.yaml',
                       help='配置文件路径')
    parser.add_argument('--train_data', type=str, default='data/processed/train_cold_start.csv',
                       help='训练数据路径')
    parser.add_argument('--val_data', type=str, default='data/processed/test_cold_start.csv',
                       help='验证数据路径')
    parser.add_argument('--output_dir', type=str, default='checkpoints/baselines/deepsynergy',
                       help='输出目录')
    args = parser.parse_args()
    

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    model_config = config.get('deepsynergy', {})
    training_config = config.get('training', {})
    

    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    

    logger.info("加载数据...")
    data_dir = Path('data/processed')
    
    train_df = pd.read_csv(args.train_data)
    val_df = pd.read_csv(args.val_data)
    logger.info(f"训练集: {len(train_df)} 条记录")
    logger.info(f"验证集: {len(val_df)} 条记录")
    

    with open(data_dir / 'drug_ecfp_fingerprints.pkl', 'rb') as f:
        drug_features = pickle.load(f)
    logger.info(f"加载 ECFP 指纹: {len(drug_features)} 个药物")
    
    with open(data_dir / 'cell_line_features_scaled.pkl', 'rb') as f:
        cell_features = pickle.load(f)
    logger.info(f"加载细胞系特征: {len(cell_features)} 个细胞系")
    

    train_dataset = DrugCombDataset(train_df, drug_features, cell_features)
    val_dataset = DrugCombDataset(val_df, drug_features, cell_features)
    

    val_dataset.target_mean = train_dataset.target_mean
    val_dataset.target_std = train_dataset.target_std
    

    train_loader = DataLoader(
        train_dataset,
        batch_size=model_config.get('batch_size', 128),
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=model_config.get('batch_size', 128),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    

    logger.info("\n初始化 DeepSynergy 模型...")
    

    sample_cell_feat = list(cell_features.values())[0]
    context_dim = len(sample_cell_feat)
    
    sample_drug_feat = list(drug_features.values())[0]
    drug_dim = len(sample_drug_feat)
    
    model = DeepSynergy(
        drug_channels=drug_dim,
        context_channels=context_dim,
        hidden_dim=model_config.get('hidden_dim', 256),
        dropout=model_config.get('dropout', 0.3)
    )
    
    model = model.to(device)
    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=model_config.get('lr', 0.001),
        weight_decay=model_config.get('weight_decay', 1e-4)
    )
    criterion = nn.MSELoss()
    

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    num_epochs = model_config.get('num_epochs', 100)
    best_val_loss = float('inf')
    best_epoch = 0
    
    logger.info(f"\n开始训练，共 {num_epochs} 个 epoch...")
    
    for epoch in range(num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
        

        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        logger.info(f"训练损失: {train_loss:.6f}")
        

        val_metrics = evaluate(
            model, val_loader, device,
            train_dataset.target_mean, train_dataset.target_std
        )
        logger.info(f"验证指标:")
        logger.info(f"  PCC:  {val_metrics['PCC']:.4f}")
        logger.info(f"  RMSE: {val_metrics['RMSE']:.4f}")
        logger.info(f"  MAE:  {val_metrics['MAE']:.4f}")
        

        val_loss = val_metrics['RMSE']
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch + 1,
                'val_metrics': val_metrics,
                'target_mean': train_dataset.target_mean,
                'target_std': train_dataset.target_std
            }, output_dir / 'best_model.pt')
            logger.info(f"  ✓ 保存最佳模型 (RMSE: {val_loss:.4f})")
    
    logger.info(f"\n训练完成！最佳模型在 epoch {best_epoch}，RMSE: {best_val_loss:.4f}")
    logger.info(f"模型已保存到: {output_dir / 'best_model.pt'}")


if __name__ == '__main__':
    main()
