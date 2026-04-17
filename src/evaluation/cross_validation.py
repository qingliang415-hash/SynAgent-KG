import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import logging
import pickle
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Subset

from src.models.synagent_kg import SynAgentKGSynergy
from src.training.dataset import DrugCombDataset, collate_fn
from src.evaluation.evaluate import Evaluator, print_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_kfold_cv(
    model_class,
    dataset: DrugCombDataset,
    kfold_splits_path: Path,
    device: str = 'cuda',
    batch_size: int = 32,
    num_epochs: int = 50
) -> List[Dict]:

    with open(kfold_splits_path, 'rb') as f:
        kfold_splits = pickle.load(f)

    all_results = []

    for fold, (train_idx, val_idx) in kfold_splits.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"Fold {fold + 1}/5")
        logger.info(f"{'='*50}")


        # train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)

        # train_loader = DataLoader(
        #     train_subset,
        #     batch_size=batch_size,
        #     shuffle=True,
        #     collate_fn=collate_fn,
        #     num_workers=0
        # )
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )


        model = model_class()


        logger.info("训练模型...")


        logger.info("评估模型...")
        evaluator = Evaluator(model, val_loader, device=device)
        metrics = evaluator.evaluate()

        all_results.append(metrics)
        print_metrics(metrics)

    return all_results


def aggregate_cv_results(results: List[Dict]) -> Dict:
    import numpy as np

    aggregated = {}
    for key in results[0].keys():
        values = [r[key] for r in results]
        aggregated[f'{key}_mean'] = np.mean(values)
        aggregated[f'{key}_std'] = np.std(values)

    return aggregated


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/processed/cleaned_data.csv')
    parser.add_argument('--splits', type=str, default='data/processed/kfold_splits.pkl')
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()


    data_dir = Path('data/processed')
    smiles_map_path = data_dir / 'drug_smiles_map.pkl'
    semantic_emb_path = data_dir / 'semantic_embeddings.pkl'


    dataset = DrugCombDataset(
        args.data,
        smiles_map_path=smiles_map_path,
        semantic_emb_path=semantic_emb_path
    )


    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = run_kfold_cv(
        SynAgentKGSynergy,
        dataset,
        Path(args.splits),
        device=device,
        batch_size=args.batch_size
    )


    aggregated = aggregate_cv_results(results)
    logger.info("\n交叉验证汇总结果:")
    for key, value in aggregated.items():
        logger.info(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
