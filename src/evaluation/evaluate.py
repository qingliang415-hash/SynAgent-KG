import sys
from pathlib import Path
import logging
import numpy as np
import torch
import yaml
from scipy.stats import pearsonr
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error
)
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.models.synagent_kg import SynAgentKGSynergy
from src.training.dataset import DrugCombDataset, collate_fn
from src.features.structural_features import get_node_dim, get_edge_dim

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Evaluator:

    def __init__(
        self,
        model: SynAgentKGSynergy,
        data_loader: DataLoader,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.data_loader = data_loader
        self.device = device

    @torch.no_grad()
    def evaluate(self, verbose: bool = True, log_interval: int = 50) -> dict:
        self.model.eval()
        

        total_batches = len(self.data_loader)
        total_samples = len(self.data_loader.dataset)
        logger.info(f"开始评估: 总样本数={total_samples}, 总批次={total_batches}, 批次大小={self.data_loader.batch_size}")
        if verbose:
            logger.info(f"日志输出间隔: 每 {log_interval} 个batch输出一次统计信息")

        all_reg_preds = []
        all_reg_targets = []
        all_cls_preds = []
        all_cls_targets = []
        

        batch_reg_preds = []
        batch_reg_targets = []
        batch_cls_preds = []
        batch_cls_targets = []
        
        import time
        start_time = time.time()
        batch_times = []

        for batch_idx, batch in enumerate(tqdm(self.data_loader, desc="Evaluating")):
            batch_start_time = time.time()
            sem_emb1 = batch['sem_emb1'].to(self.device)
            sem_emb2 = batch['sem_emb2'].to(self.device)
            has_structure = batch['has_structure'].to(self.device)
            synergy_score = batch['synergy_score'].to(self.device)
            synergy_label = batch['synergy_label'].to(self.device)
            

            cell_line_id = batch.get('cell_line_id')
            if cell_line_id is not None:
                cell_line_id = cell_line_id.to(self.device)
            
            cell_line_expression = batch.get('cell_line_expression')
            if cell_line_expression is not None:
                cell_line_expression = cell_line_expression.to(self.device)


            motif_ids1 = batch.get('motif_ids1')
            motif_ids2 = batch.get('motif_ids2')
            if motif_ids1 is not None: motif_ids1 = motif_ids1.to(self.device)
            if motif_ids2 is not None: motif_ids2 = motif_ids2.to(self.device)
            

            target_ids1 = batch.get('target_ids1')
            target_ids2 = batch.get('target_ids2')
            if target_ids1 is not None: target_ids1 = target_ids1.to(self.device)
            if target_ids2 is not None: target_ids2 = target_ids2.to(self.device)


            struct_x = None
            struct_edge_index = None
            struct_edge_attr = None
            struct_batch = None

            if batch['graph1'] is not None and batch['graph2'] is not None:
                graph1 = batch['graph1'].to(self.device)
                graph2 = batch['graph2'].to(self.device)

                from torch_geometric.data import Batch
                combined_graphs = [graph1, graph2]
                combined_batch = Batch.from_data_list(combined_graphs)

                struct_x = combined_batch.x
                struct_edge_index = combined_batch.edge_index
                struct_edge_attr = combined_batch.edge_attr
                struct_batch = combined_batch.batch


            reg_pred, cls_pred = self.model(
                struct_x=struct_x,
                struct_edge_index=struct_edge_index,
                struct_edge_attr=struct_edge_attr,
                struct_batch=struct_batch,
                sem_emb_drug1=sem_emb1,
                sem_emb_drug2=sem_emb2,
                target_ids1=target_ids1,
                target_ids2=target_ids2,
                cell_line_id=cell_line_id,
                cell_line_expression=cell_line_expression,
                has_structure=has_structure,
                data_has_structure=has_structure,
                motif_ids1=motif_ids1,
                motif_ids2=motif_ids2
            )


            reg_pred_np = reg_pred.cpu().numpy()
            reg_target_np = synergy_score.cpu().numpy()
            cls_pred_np = cls_pred.cpu().numpy()
            cls_target_np = synergy_label.cpu().numpy()
            
            all_reg_preds.append(reg_pred_np)
            all_reg_targets.append(reg_target_np)
            all_cls_preds.append(cls_pred_np)
            all_cls_targets.append(cls_target_np)
            

            batch_reg_preds.extend(reg_pred_np.flatten())
            batch_reg_targets.extend(reg_target_np.flatten())
            batch_cls_preds.extend(cls_pred_np.flatten())
            batch_cls_targets.extend(cls_target_np.flatten())
            

            batch_time = time.time() - batch_start_time
            batch_times.append(batch_time)
            

            if verbose and (batch_idx + 1) % log_interval == 0:
                processed_samples = (batch_idx + 1) * self.data_loader.batch_size
                progress = (batch_idx + 1) / total_batches * 100
                avg_batch_time = np.mean(batch_times[-log_interval:])
                samples_per_sec = self.data_loader.batch_size / avg_batch_time if avg_batch_time > 0 else 0
                

                if len(batch_reg_preds) > 0:
                    current_reg_preds = np.array(batch_reg_preds)
                    current_reg_targets = np.array(batch_reg_targets)
                    current_cls_preds = np.array(batch_cls_preds)
                    current_cls_targets = np.array(batch_cls_targets)
                    

                    current_mse = mean_squared_error(current_reg_targets, current_reg_preds)
                    current_mae = mean_absolute_error(current_reg_targets, current_reg_preds)
                    try:
                        current_pcc, _ = pearsonr(current_reg_targets, current_reg_preds)
                    except:
                        current_pcc = 0.0
                    

                    current_cls_binary = (current_cls_preds > 0.5).astype(int)
                    try:
                        current_auc = roc_auc_score(current_cls_targets, current_cls_preds)
                    except:
                        current_auc = 0.0
                    current_acc = accuracy_score(current_cls_targets, current_cls_binary)
                    
                    logger.info(f"[Batch {batch_idx + 1}/{total_batches}] 进度: {progress:.1f}% | "
                              f"已处理: {processed_samples}/{total_samples} 样本 | "
                              f"速度: {samples_per_sec:.1f} 样本/秒")
                    logger.info(f"  中间指标 - PCC: {current_pcc:.4f} | MSE: {current_mse:.4f} | "
                              f"MAE: {current_mae:.4f} | AUC: {current_auc:.4f} | "
                              f"Acc: {current_acc:.4f}")
                else:
                    logger.info(f"[Batch {batch_idx + 1}/{total_batches}] 进度: {progress:.1f}% | "
                              f"已处理: {processed_samples}/{total_samples} 样本 | "
                              f"速度: {samples_per_sec:.1f} 样本/秒")
                

                if torch.cuda.is_available():
                    memory_allocated = torch.cuda.memory_allocated(self.device) / 1024**3  # GB
                    memory_reserved = torch.cuda.memory_reserved(self.device) / 1024**3  # GB
                    logger.info(f"  GPU内存: 已分配={memory_allocated:.2f}GB, 已保留={memory_reserved:.2f}GB")


        total_time = time.time() - start_time
        avg_batch_time = np.mean(batch_times) if batch_times else 0
        total_samples_processed = len(batch_reg_preds)
        overall_samples_per_sec = total_samples_processed / total_time if total_time > 0 else 0
        
        logger.info("=" * 60)
        logger.info("评估完成!")
        logger.info(f"  总耗时: {total_time:.2f}秒 ({total_time/60:.2f}分钟)")
        logger.info(f"  平均批次时间: {avg_batch_time*1000:.2f}ms")
        logger.info(f"  处理速度: {overall_samples_per_sec:.1f} 样本/秒")
        logger.info(f"  总样本数: {total_samples_processed}")
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated(self.device) / 1024**3
            memory_reserved = torch.cuda.memory_reserved(self.device) / 1024**3
            logger.info(f"  GPU内存: 已分配={memory_allocated:.2f}GB, 已保留={memory_reserved:.2f}GB")
        logger.info("=" * 60)
        

        logger.info("合并预测结果并计算最终指标...")
        reg_preds = np.concatenate(all_reg_preds).flatten()
        reg_targets = np.concatenate(all_reg_targets).flatten()
        cls_preds = np.concatenate(all_cls_preds).flatten()
        cls_targets = np.concatenate(all_cls_targets).flatten()
        
        logger.info(f"  回归预测: {len(reg_preds)} 个样本, 范围: [{reg_preds.min():.4f}, {reg_preds.max():.4f}], 均值: {reg_preds.mean():.4f}")
        logger.info(f"  回归目标: {len(reg_targets)} 个样本, 范围: [{reg_targets.min():.4f}, {reg_targets.max():.4f}], 均值: {reg_targets.mean():.4f}")
        logger.info(f"  分类预测: {len(cls_preds)} 个样本, 范围: [{cls_preds.min():.4f}, {cls_preds.max():.4f}], 均值: {cls_preds.mean():.4f}")
        logger.info(f"  分类目标: {len(cls_targets)} 个样本, 正样本数: {cls_targets.sum()}, 负样本数: {len(cls_targets) - cls_targets.sum()}")


        logger.info("计算回归指标...")
        mse = mean_squared_error(reg_targets, reg_preds)
        mae = mean_absolute_error(reg_targets, reg_preds)
        rmse = np.sqrt(mse)

        try:
            pcc, p_value = pearsonr(reg_targets, reg_preds)
            logger.info(f"  PCC: {pcc:.4f} (p-value: {p_value:.2e})")
        except Exception as e:
            logger.warning(f"  计算PCC失败: {e}")
            pcc, p_value = 0.0, 1.0


        logger.info("计算分类指标...")
        cls_preds_binary = (cls_preds > 0.5).astype(int)

        try:
            auc = roc_auc_score(cls_targets, cls_preds)
            logger.info(f"  AUC: {auc:.4f}")
        except Exception as e:
            logger.warning(f"  计算AUC失败: {e}")
            auc = 0.0

        accuracy = accuracy_score(cls_targets, cls_preds_binary)
        precision = precision_score(cls_targets, cls_preds_binary, zero_division=0)
        recall = recall_score(cls_targets, cls_preds_binary, zero_division=0)
        f1 = f1_score(cls_targets, cls_preds_binary, zero_division=0)

        metrics = {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'PCC': pcc,
            'PCC_p_value': p_value,
            'AUC': auc,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1': f1
        }

        return metrics


def print_metrics(metrics: dict):
    print("\n" + "="*50)
    print("评估结果 (SOTA Model)")
    print("="*50)
    print("\n[回归任务指标]")
    print(f"  PCC:  {metrics['PCC']:.4f} (Key Metric)")
    print(f"  MSE:  {metrics['MSE']:.4f}")
    print(f"  RMSE: {metrics['RMSE']:.4f}")
    print(f"  MAE:  {metrics['MAE']:.4f}")

    print("\n[分类任务指标]")
    print(f"  AUC:       {metrics['AUC']:.4f}")
    print(f"  Accuracy:  {metrics['Accuracy']:.4f}")
    print(f"  F1 Score:  {metrics['F1']:.4f}")
    print("="*50 + "\n")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--data', type=str, required=True, help='测试数据路径')
    parser.add_argument('--config', type=str, default=None, help='训练时使用的配置文件路径（可选，用于自动匹配模型参数）')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--strict', action='store_true', help='使用严格模式加载权重（默认：非严格模式，允许部分权重不匹配）')
    parser.add_argument('--verbose', action='store_true', default=True, help='输出详细的评估过程日志（默认：开启）')
    parser.add_argument('--quiet', action='store_true', help='静默模式，只输出最终结果（覆盖--verbose）')
    parser.add_argument('--log_interval', type=int, default=50, help='每处理多少个batch输出一次中间统计信息（默认：50）')
    args = parser.parse_args()
    

    verbose = args.verbose and not args.quiet

    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")


    data_dir = Path('data/processed')
    smiles_map_path = data_dir / 'drug_smiles_map.pkl'
    semantic_emb_path = data_dir / 'semantic_embeddings.pkl'
    cell_feature_path = data_dir / 'cell_line_features_shrunk.pkl'
    pathway_matrix_path = data_dir / 'pathway_manager.pkl' # V3.0


    logger.info(f"加载测试数据集: {args.data}")
    test_dataset = DrugCombDataset(
        args.data,
        smiles_map_path=smiles_map_path,
        semantic_emb_path=semantic_emb_path,
        cell_feature_path=cell_feature_path
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4
    )


    detected_semantic_dim = test_dataset.embedding_dim
    num_total_targets = getattr(test_dataset, 'num_total_targets', 0)
    adjusted_num_targets = num_total_targets + 1 if num_total_targets > 0 else 0
    num_motifs = getattr(test_dataset, 'num_motifs', 0)
    

    num_cell_lines = getattr(test_dataset, 'num_cell_lines', 1)
    use_cell_line = num_cell_lines > 1
    use_expression = getattr(test_dataset, 'use_expression', False)
    num_genes = getattr(test_dataset, 'num_genes', 19205)

    logger.info("自动检测模型参数:")
    logger.info(f"  - Semantic Dim: {detected_semantic_dim}")
    logger.info(f"  - Num Targets: {num_total_targets} (Model Input: {adjusted_num_targets})")
    logger.info(f"  - Motif Vocab: {num_motifs}")
    logger.info(f"  - Cell Lines: {num_cell_lines}")


    model_config = {}
    if args.config:
        config_path = Path(args.config)
        if config_path.exists():
            logger.info(f"从配置文件加载模型参数: {config_path}")
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            model_config = config.get('model', {})
            logger.info("✓ 配置文件加载成功")
        else:
            logger.error(f"配置文件不存在: {config_path}")
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
    else:
        logger.warning("=" * 60)
        logger.warning("⚠️  警告：未提供配置文件 (--config)")
        logger.warning("   将使用模型类的默认参数，可能与训练时不一致！")
        logger.warning("   强烈建议使用 --config 参数指定训练时的配置文件")
        logger.warning("=" * 60)
    


    hidden_dim = model_config.get('hidden_dim', 128)
    num_structural_layers = model_config.get('num_structural_layers', 3)
    num_heads = model_config.get('num_heads', 4)
    dropout = model_config.get('dropout', 0.1)
    use_kg_augmentation = model_config.get('use_kg_augmentation', False)
    use_motif_gnn = model_config.get('use_motif_gnn', False)
    
    logger.info("模型配置参数:")
    logger.info(f"  - Hidden Dim: {hidden_dim} {'(来自配置文件)' if args.config and 'hidden_dim' in model_config else '(使用默认值)'}")
    logger.info(f"  - Num Structural Layers: {num_structural_layers} {'(来自配置文件)' if args.config and 'num_structural_layers' in model_config else '(使用默认值)'}")
    logger.info(f"  - Num Heads: {num_heads} {'(来自配置文件)' if args.config and 'num_heads' in model_config else '(使用默认值)'}")
    logger.info(f"  - Dropout: {dropout} {'(来自配置文件)' if args.config and 'dropout' in model_config else '(使用默认值)'}")
    logger.info(f"  - Use KG Augmentation: {use_kg_augmentation} {'(来自配置文件)' if args.config and 'use_kg_augmentation' in model_config else '(使用默认值)'}")
    logger.info(f"  - Use Motif GNN: {use_motif_gnn} {'(来自配置文件)' if args.config and 'use_motif_gnn' in model_config else '(使用默认值)'}")


    model = SynAgentKGSynergy(
        hidden_dim=hidden_dim,
        node_dim=get_node_dim(),
        edge_dim=get_edge_dim(),
        num_structural_layers=num_structural_layers,
        num_heads=num_heads,
        dropout=dropout,
        

        semantic_dim=detected_semantic_dim,
        num_total_targets=adjusted_num_targets,
        num_cell_lines=num_cell_lines,
        use_cell_line=use_cell_line,
        use_expression=use_expression,
        num_genes=num_genes,
        

        use_kg_augmentation=use_kg_augmentation,
        pathway_matrix_path=str(pathway_matrix_path) if use_kg_augmentation else None,
        use_motif_gnn=use_motif_gnn,
        motif_vocab_size=num_motifs if use_motif_gnn else 0
    )


    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"检查点不存在: {checkpoint_path}")

    logger.info(f"加载模型权重: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    

    state_dict = checkpoint['model_state_dict']
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    


    load_strict = args.strict
    if load_strict:
        logger.info("使用严格模式加载权重（要求完全匹配）")
    else:
        logger.info("使用非严格模式加载权重（允许部分权重不匹配）")
    
    try:
        missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=load_strict)
        
        if missing_keys:
            logger.warning(f"权重加载警告：有 {len(missing_keys)} 个键在检查点中未找到（将使用随机初始化）")
            if len(missing_keys) <= 20:
                for key in missing_keys[:20]:
                    logger.warning(f"  - Missing: {key}")
            else:
                for key in missing_keys[:10]:
                    logger.warning(f"  - Missing: {key}")
                logger.warning(f"  ... 还有 {len(missing_keys) - 10} 个缺失的键")
        
        if unexpected_keys:
            logger.warning(f"权重加载警告：有 {len(unexpected_keys)} 个键在检查点中存在但当前模型不需要（将被忽略）")
            if len(unexpected_keys) <= 20:
                for key in unexpected_keys[:20]:
                    logger.warning(f"  - Unexpected: {key}")
            else:
                for key in unexpected_keys[:10]:
                    logger.warning(f"  - Unexpected: {key}")
                logger.warning(f"  ... 还有 {len(unexpected_keys) - 10} 个意外的键")
        
        if not missing_keys and not unexpected_keys:
            logger.info("权重加载成功！所有键完全匹配")
        else:
            logger.info(f"权重加载完成（部分匹配：缺失 {len(missing_keys)} 个，多余 {len(unexpected_keys)} 个）")
            
    except RuntimeError as e:
        if "size mismatch" in str(e) or "Missing key" in str(e):
            logger.error(f"权重加载失败: {e}")
            logger.error("\n可能的原因：")
            logger.error("1. 模型结构与训练时不一致（检查点可能是用旧版本代码训练的）")
            logger.error("2. 配置文件参数（hidden_dim, num_structural_layers等）与训练时不一致")
            logger.error("3. 建议：使用 --config 参数指定训练时使用的配置文件")
            logger.error("4. 或者：检查点文件与当前代码版本不兼容，需要重新训练")
            if not load_strict:
                logger.error("\n提示：当前已使用非严格模式，如果仍然失败，说明模型结构差异太大")
        raise e


    evaluator = Evaluator(model, test_loader, device=device)
    metrics = evaluator.evaluate(verbose=verbose, log_interval=args.log_interval)


    print_metrics(metrics)

    return metrics


if __name__ == "__main__":
    main()
