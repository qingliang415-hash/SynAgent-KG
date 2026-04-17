import copy
import inspect
import json
import logging
import math
import random
from pathlib import Path
from typing import Dict, Optional, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.features.structural_features import get_node_dim, get_edge_dim
from src.models.contrastive_alignment import ContrastiveAlignment
from src.models.synagent_kg import SynAgentKGSynergy
from src.training.curriculum import CurriculumTrainer
from src.training.dataset import DrugCombDataset, collate_fn
from src.training.losses import FixedWeightedLoss, UncertaintyWeightedLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# =========================================================
# Utility helpers
# =========================================================
def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def infer_split_mode(train_path: Path, training_config: Dict) -> str:
    mode = training_config.get("split_mode")
    if mode in {"random", "cold_start"}:
        return mode

    path_str = str(train_path).lower()
    if "cold_start" in path_str:
        return "cold_start"
    return "random"


def make_inner_split_df(
    train_df: pd.DataFrame,
    mode: str,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    required_cols = ["drug1", "drug2", "cell_line_id", "synergy_loewe"]
    df = train_df.dropna(subset=required_cols).copy().reset_index(drop=True)

    if len(df) < 10:
        raise ValueError("训练集过小，无法安全切 inner val。")

    rng = np.random.default_rng(seed)

    if mode == "random":
        indices = np.arange(len(df))
        rng.shuffle(indices)
        n_val = max(1, int(len(df) * val_ratio))
        val_idx = set(indices[:n_val].tolist())
        fit_mask = ~df.index.isin(val_idx)
        fit_df = df.loc[fit_mask].reset_index(drop=True)
        val_df = df.loc[~fit_mask].reset_index(drop=True)
        return fit_df, val_df

    if mode == "cold_start":
        all_drugs = sorted(list(set(df["drug1"]) | set(df["drug2"])))
        if len(all_drugs) < 4:
            logger.warning("唯一药物数量过少，cold_start inner split 回退为 random split。")
            return make_inner_split_df(df, mode="random", val_ratio=val_ratio, seed=seed)

        all_drugs = np.array(all_drugs)
        rng.shuffle(all_drugs)

        n_val_drugs = max(1, int(len(all_drugs) * val_ratio))
        val_drugs_set = set(all_drugs[:n_val_drugs].tolist())
        fit_drugs_set = set(all_drugs[n_val_drugs:].tolist())


        fit_mask = df.apply(
            lambda row: row["drug1"] in fit_drugs_set and row["drug2"] in fit_drugs_set,
            axis=1,
        )

        fit_df = df.loc[fit_mask].reset_index(drop=True)
        val_df = df.loc[~fit_mask].reset_index(drop=True)


        if len(fit_df) == 0 or len(val_df) == 0:
            logger.warning("cold_start inner split 产生空集合，回退为 random split。")
            return make_inner_split_df(df, mode="random", val_ratio=val_ratio, seed=seed)

        return fit_df, val_df

    raise ValueError(f"Unsupported split mode: {mode}")


def materialize_inner_split_csvs(
    outer_train_path: Path,
    checkpoint_dir: Path,
    mode: str,
    val_ratio: float,
    seed: int,
) -> Tuple[Path, Path]:
    train_df = pd.read_csv(outer_train_path)
    fit_df, inner_val_df = make_inner_split_df(train_df, mode=mode, val_ratio=val_ratio, seed=seed)

    split_dir = checkpoint_dir / "_inner_split"
    split_dir.mkdir(parents=True, exist_ok=True)

    fit_csv = split_dir / "fit_train.csv"
    inner_val_csv = split_dir / "inner_val.csv"
    fit_df.to_csv(fit_csv, index=False)
    inner_val_df.to_csv(inner_val_csv, index=False)

    logger.info(
        f"Inner split generated | mode={mode} | fit={len(fit_df)} | inner_val={len(inner_val_df)}"
    )
    return fit_csv, inner_val_csv


def build_dataset_compat(
    csv_path: Path,
    smiles_map_path: Path,
    semantic_emb_path: Path,
    cell_feature_path: Path,
    target_stats=None,
    cell_line_to_id=None,
):
    kwargs = {"cell_feature_path": cell_feature_path}
    if target_stats is not None:
        kwargs["target_stats"] = target_stats

    sig = inspect.signature(DrugCombDataset.__init__)
    supports_shared_cell_vocab = "cell_line_to_id" in sig.parameters

    if supports_shared_cell_vocab and cell_line_to_id is not None:
        kwargs["cell_line_to_id"] = cell_line_to_id
    elif cell_line_to_id is not None and not supports_shared_cell_vocab:
        logger.warning(
            "当前 DrugCombDataset 尚未支持共享 cell_line_to_id；脚本仍可运行，"
            "但 cell line 映射一致性问题尚未完全修复。"
        )

    return DrugCombDataset(csv_path, smiles_map_path, semantic_emb_path, **kwargs)


# =========================================================
# Trainer
# =========================================================
class Trainer:
    def __init__(
        self,
        model: SynAgentKGSynergy,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: str = "cuda",
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        modality_dropout_prob: float = 0.2,
        scheduler_patience: int = 10,
        scheduler_type: str = "plateau",
        warmup_epochs: int = 0,
        num_epochs: int = 100,
        use_ema: bool = False,
        ema_decay: float = 0.9999,
        grad_clip_norm: float = 1.0,
        checkpoint_dir: Path = Path("checkpoints"),
        use_contrastive: bool = False,
        contrastive_weight: float = 0.1,
        use_curriculum: bool = False,
        curriculum_stages: Optional[List[str]] = None,
        curriculum_epochs: Optional[List[int]] = None,
        reg_weight: float = 10.0,
        cls_weight: float = 1.0,
        use_uncertainty_weighted_loss: bool = False,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.modality_dropout_prob = modality_dropout_prob
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.scheduler_type = scheduler_type
        self.grad_clip_norm = grad_clip_norm
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.num_epochs = num_epochs

        # EMA
        if self.use_ema:
            self.ema_model = copy.deepcopy(model).to(device)
            for param in self.ema_model.parameters():
                param.requires_grad = False
            logger.info(f"EMA enabled, decay={self.ema_decay}")
        else:
            self.ema_model = None

        # Loss
        if use_uncertainty_weighted_loss:
            self.criterion = UncertaintyWeightedLoss(use_contrastive=False).to(device)
            logger.info("Using UncertaintyWeightedLoss(reg/cls)")
        else:
            self.criterion = FixedWeightedLoss(reg_weight=reg_weight, cls_weight=cls_weight).to(device)
            logger.info(f"Using FixedWeightedLoss(reg_weight={reg_weight}, cls_weight={cls_weight})")

        self.train_history = []
        self.val_history = []

        # Contrastive
        self.use_contrastive = use_contrastive
        self.contrastive_weight = contrastive_weight
        if self.use_contrastive:
            hidden_dim = model.structural_tower.hidden_dim
            self.contrastive_module = ContrastiveAlignment(
                hidden_dim=hidden_dim,
                projection_dim=128,
                temperature=0.07,
            ).to(device)
        else:
            self.contrastive_module = None

        # Curriculum
        self.use_curriculum = use_curriculum
        if self.use_curriculum:
            logger.warning(
                "建议第一轮可信重跑先关闭 use_curriculum。"
                "此处保留兼容，但并不建议当前实验开启。"
            )
            self.curriculum = CurriculumTrainer(
                model=model,
                stages=curriculum_stages or ["structure", "semantic", "full"],
                stage_epochs=curriculum_epochs or [10, 10, 80],
            )
            self.curriculum.setup_stage(self.curriculum.get_current_stage())
        else:
            self.curriculum = None

        # Optimizer
        params = [p for p in self.model.parameters() if p.requires_grad]
        if self.use_contrastive and self.contrastive_module is not None:
            params += list(self.contrastive_module.parameters())

        self.optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

        # Scheduler
        if self.scheduler_type == "cosine_warmup":
            num_warmup_steps = warmup_epochs * len(train_loader)
            num_training_steps = num_epochs * len(train_loader)
            self.scheduler = self._get_cosine_with_warmup_scheduler(
                self.optimizer, num_warmup_steps, num_training_steps
            )
            self.scheduler_step_on_epoch = False
        elif self.scheduler_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=num_epochs, eta_min=1e-6
            )
            self.scheduler_step_on_epoch = True
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=0.5,
                patience=scheduler_patience,
            )
            self.scheduler_step_on_epoch = False

    @staticmethod
    def _get_cosine_with_warmup_scheduler(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5):
        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(
                max(1, num_training_steps - num_warmup_steps)
            )
            return max(
                0.0,
                0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)),
            )

        return LambdaLR(optimizer, lr_lambda)

    def _update_ema(self):
        if not self.use_ema or self.ema_model is None:
            return

        with torch.no_grad():
            for ema_param, param in zip(self.ema_model.parameters(), self.model.parameters()):
                ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1 - self.ema_decay)

    def _prepare_graph_inputs(self, batch):
        struct_x = None
        struct_edge_index = None
        struct_edge_attr = None
        struct_batch = None

        if batch["graph1"] is not None:
            graph1 = batch["graph1"].to(self.device)
            graph2 = batch["graph2"].to(self.device)

            from torch_geometric.data import Batch

            g1_list = graph1.to_data_list()
            g2_list = graph2.to_data_list()
            combined_batch = Batch.from_data_list(g1_list + g2_list)

            struct_x = combined_batch.x
            struct_edge_index = combined_batch.edge_index
            struct_edge_attr = combined_batch.edge_attr
            struct_batch = combined_batch.batch

        return struct_x, struct_edge_index, struct_edge_attr, struct_batch

    def _common_batch_tensors(self, batch):
        sem_emb1 = batch["sem_emb1"].to(self.device)
        sem_emb2 = batch["sem_emb2"].to(self.device)
        has_structure = batch["has_structure"].to(self.device)

        cell_line_id = batch.get("cell_line_id")
        if cell_line_id is not None:
            cell_line_id = cell_line_id.to(self.device)

        cell_line_expression = batch.get("cell_line_expression")
        if cell_line_expression is not None:
            cell_line_expression = cell_line_expression.to(self.device)

        synergy_score = batch["synergy_score"].to(self.device)
        synergy_label = batch["synergy_label"].to(self.device)

        motif_ids1 = batch.get("motif_ids1")
        motif_ids2 = batch.get("motif_ids2")
        if motif_ids1 is not None:
            motif_ids1 = motif_ids1.to(self.device)
        if motif_ids2 is not None:
            motif_ids2 = motif_ids2.to(self.device)

        return {
            "sem_emb1": sem_emb1,
            "sem_emb2": sem_emb2,
            "has_structure": has_structure,
            "cell_line_id": cell_line_id,
            "cell_line_expression": cell_line_expression,
            "synergy_score": synergy_score,
            "synergy_label": synergy_label,
            "motif_ids1": motif_ids1,
            "motif_ids2": motif_ids2,
        }

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for batch in pbar:
            batch_tensors = self._common_batch_tensors(batch)

            keep_structure_prob = 1.0 - self.modality_dropout_prob
            random_mask = torch.rand(len(batch_tensors["has_structure"]), device=self.device) < keep_structure_prob
            final_structure_mask = batch_tensors["has_structure"].bool() & random_mask

            struct_x, struct_edge_index, struct_edge_attr, struct_batch = self._prepare_graph_inputs(batch)

            return_features = self.use_contrastive
            forward_result = self.model(
                struct_x=struct_x,
                struct_edge_index=struct_edge_index,
                struct_edge_attr=struct_edge_attr,
                struct_batch=struct_batch,
                sem_emb_drug1=batch_tensors["sem_emb1"],
                sem_emb_drug2=batch_tensors["sem_emb2"],
                cell_line_id=batch_tensors["cell_line_id"],
                cell_line_expression=batch_tensors["cell_line_expression"],
                has_structure=final_structure_mask,
                data_has_structure=batch_tensors["has_structure"],
                motif_ids1=batch_tensors["motif_ids1"],
                motif_ids2=batch_tensors["motif_ids2"],
                return_features=return_features,
            )

            if return_features:
                reg_pred, cls_pred, features = forward_result
            else:
                reg_pred, cls_pred = forward_result
                features = None

            loss, _ = self.criterion(
                reg_pred,
                batch_tensors["synergy_score"],
                cls_pred,
                batch_tensors["synergy_label"],
            )

            if self.use_contrastive and features is not None:
                struct_d1 = features["struct_drug1"]
                sem_d1 = features["sem_drug1"]
                valid_mask = final_structure_mask.bool()

                if valid_mask.sum() > 0:
                    curr_struct = struct_d1[valid_mask]
                    curr_sem = sem_d1[valid_mask]

                    unique_vals, inverse_indices = torch.unique(
                        curr_sem, dim=0, return_inverse=True, sorted=False
                    )
                    perm = torch.arange(
                        inverse_indices.size(0),
                        dtype=torch.long,
                        device=inverse_indices.device,
                    )
                    unique_indices = torch.zeros(
                        unique_vals.size(0),
                        dtype=torch.long,
                        device=inverse_indices.device,
                    )
                    unique_indices.scatter_(0, inverse_indices, perm)

                    unique_struct = curr_struct[unique_indices]
                    unique_sem = curr_sem[unique_indices]

                    if len(unique_struct) > 1:
                        contrastive_loss = self.contrastive_module(unique_struct, unique_sem)
                        loss = loss + self.contrastive_weight * contrastive_loss

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)
            self.optimizer.step()
            self._update_ema()

            if self.scheduler_type == "cosine_warmup":
                self.scheduler.step()

            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return {"loss": total_loss / max(1, n_batches)}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        eval_model = self.ema_model if (self.use_ema and self.ema_model is not None) else self.model
        eval_model.eval()

        total_loss = 0.0
        all_reg_preds = []
        all_reg_targets = []

        for batch in self.val_loader:
            batch_tensors = self._common_batch_tensors(batch)
            struct_x, struct_edge_index, struct_edge_attr, struct_batch = self._prepare_graph_inputs(batch)

            reg_pred, cls_pred = eval_model(
                struct_x=struct_x,
                struct_edge_index=struct_edge_index,
                struct_edge_attr=struct_edge_attr,
                struct_batch=struct_batch,
                sem_emb_drug1=batch_tensors["sem_emb1"],
                sem_emb_drug2=batch_tensors["sem_emb2"],
                cell_line_id=batch_tensors["cell_line_id"],
                cell_line_expression=batch_tensors["cell_line_expression"],
                has_structure=batch_tensors["has_structure"],
                data_has_structure=batch_tensors["has_structure"],
                motif_ids1=batch_tensors["motif_ids1"],
                motif_ids2=batch_tensors["motif_ids2"],
            )

            loss, _ = self.criterion(
                reg_pred,
                batch_tensors["synergy_score"],
                cls_pred,
                batch_tensors["synergy_label"],
            )
            total_loss += loss.item()

            all_reg_preds.append(reg_pred.cpu().numpy())
            all_reg_targets.append(batch_tensors["synergy_score"].cpu().numpy())

        from scipy.stats import pearsonr

        flat_preds = np.concatenate(all_reg_preds).flatten()
        flat_targets = np.concatenate(all_reg_targets).flatten()

        try:
            val_pcc, _ = pearsonr(flat_targets, flat_preds)
        except Exception:
            val_pcc = 0.0

        return {
            "loss": total_loss / max(1, len(self.val_loader)),
            "pcc": float(val_pcc),
        }

    @torch.no_grad()
    def predict(self, loader: DataLoader):
        eval_model = self.ema_model if (self.use_ema and self.ema_model is not None) else self.model
        eval_model.eval()

        all_reg_preds = []
        all_reg_targets = []
        all_cls_preds = []
        all_cls_targets = []

        logger.info("Running final prediction on outer test set...")
        for batch in tqdm(loader, desc="Predicting"):
            batch_tensors = self._common_batch_tensors(batch)
            struct_x, struct_edge_index, struct_edge_attr, struct_batch = self._prepare_graph_inputs(batch)

            reg_pred, cls_pred = eval_model(
                struct_x=struct_x,
                struct_edge_index=struct_edge_index,
                struct_edge_attr=struct_edge_attr,
                struct_batch=struct_batch,
                sem_emb_drug1=batch_tensors["sem_emb1"],
                sem_emb_drug2=batch_tensors["sem_emb2"],
                cell_line_id=batch_tensors["cell_line_id"],
                cell_line_expression=batch_tensors["cell_line_expression"],
                has_structure=batch_tensors["has_structure"],
                data_has_structure=batch_tensors["has_structure"],
                motif_ids1=batch_tensors["motif_ids1"],
                motif_ids2=batch_tensors["motif_ids2"],
            )

            all_reg_preds.append(reg_pred.cpu().numpy())
            all_reg_targets.append(batch_tensors["synergy_score"].cpu().numpy())
            all_cls_preds.append(cls_pred.cpu().numpy())
            all_cls_targets.append(batch_tensors["synergy_label"].cpu().numpy())

        return (
            np.concatenate(all_reg_preds).flatten(),
            np.concatenate(all_reg_targets).flatten(),
            np.concatenate(all_cls_preds).flatten(),
            np.concatenate(all_cls_targets).flatten(),
        )

    def train(
        self,
        num_epochs: int = 100,
        save_best: bool = True,
        early_stop_patience: int = 20,
        early_stop_metric: str = "loss",
    ):
        best_val_loss = float("inf")
        best_val_pcc = -float("inf")
        patience_counter = 0

        for epoch in range(num_epochs):

            if self.use_curriculum:
                self.curriculum.on_epoch_end()

            train_metrics = self.train_epoch()
            self.train_history.append(train_metrics)

            if self.val_loader is not None:
                val_metrics = self.validate()
                self.val_history.append(val_metrics)

                if self.scheduler_type == "cosine_warmup":
                    pass
                elif self.scheduler_step_on_epoch:
                    self.scheduler.step()
                else:
                    monitor_metric = (
                        val_metrics["loss"]
                        if early_stop_metric == "loss"
                        else -val_metrics.get("pcc", 0.0)
                    )
                    self.scheduler.step(monitor_metric)

                val_pcc = val_metrics.get("pcc", 0.0)
                logger.info(
                    f"Epoch {epoch + 1}: "
                    f"Train Loss={train_metrics['loss']:.4f}, "
                    f"Inner Val Loss={val_metrics['loss']:.4f}, "
                    f"Inner Val PCC={val_pcc:.4f}"
                )

                improved = False
                if early_stop_metric == "loss":
                    if val_metrics["loss"] < best_val_loss:
                        best_val_loss = val_metrics["loss"]
                        improved = True
                else:
                    if val_pcc > best_val_pcc:
                        best_val_pcc = val_pcc
                        improved = True

                if improved:
                    patience_counter = 0
                    if save_best:
                        self.save_checkpoint("best_model.pt")
                        logger.info(
                            f"Epoch {epoch + 1}: Best model saved "
                            f"(Inner Val Loss={val_metrics['loss']:.4f}, PCC={val_pcc:.4f})"
                        )
                else:
                    patience_counter += 1

                if patience_counter >= early_stop_patience:
                    logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                    break

            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_metrics['loss']:.4f}")

    def save_checkpoint(self, filename: str):
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.use_ema and self.ema_model is not None:
            payload["ema_model_state_dict"] = self.ema_model.state_dict()

        if self.use_contrastive and self.contrastive_module is not None:
            payload["contrastive_module_state_dict"] = self.contrastive_module.state_dict()

        torch.save(payload, self.checkpoint_dir / filename)

    def load_checkpoint(self, ckpt_path: Path):
        state = torch.load(ckpt_path, map_location=self.device)

        if "model_state_dict" in state:
            self.model.load_state_dict(state["model_state_dict"], strict=False)

        if self.use_ema and self.ema_model is not None and "ema_model_state_dict" in state:
            self.ema_model.load_state_dict(state["ema_model_state_dict"], strict=False)

        if self.use_contrastive and self.contrastive_module is not None and "contrastive_module_state_dict" in state:
            self.contrastive_module.load_state_dict(state["contrastive_module_state_dict"], strict=False)

        logger.info(f"Loaded checkpoint: {ckpt_path}")


# =========================================================
# Main
# =========================================================
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--train_file", type=str, default=None, help="Override outer train path")
    parser.add_argument("--test_file", type=str, default=None, help="Override outer test path")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--pretrained_checkpoint", type=str, default=None, help="Path to pretrained weights")
    parser.add_argument("--epochs", type=int, default=None, help="Override num_epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch_size")
    parser.add_argument("--learning_rate", type=float, default=None, help="Override lr")
    parser.add_argument("--device", type=str, default=None, help="Override device")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    training_config = config.get("training", {})
    model_config = config.get("model", {})

    if args.train_file:
        training_config["train_path_override"] = args.train_file
    if args.test_file:
        training_config["test_path_override"] = args.test_file
    if args.pretrained_checkpoint:
        training_config["pretrained_path"] = args.pretrained_checkpoint
    if args.epochs:
        training_config["num_epochs"] = args.epochs
    if args.batch_size:
        training_config["batch_size"] = args.batch_size
    if args.learning_rate:
        training_config["lr"] = args.learning_rate
    if args.device:
        config["device"] = args.device

    seed = int(training_config.get("seed", 42))
    set_global_seed(seed)

    checkpoint_dir = Path(args.output_dir) if args.output_dir else Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path("data/processed")
    outer_train_path = Path(
        training_config.get("train_path_override", data_dir / "train_cold_start.csv")
    )
    outer_test_path = Path(
        training_config.get("test_path_override", data_dir / "test_cold_start.csv")
    )

    split_mode = infer_split_mode(outer_train_path, training_config)
    inner_val_ratio = float(training_config.get("inner_val_ratio", 0.1))

    logger.info(f"Outer Train: {outer_train_path}")
    logger.info(f"Outer Test : {outer_test_path}")
    logger.info(f"Output     : {checkpoint_dir}")
    logger.info(f"Split mode : {split_mode}")
    logger.info(f"Seed       : {seed}")

    fit_train_csv, inner_val_csv = materialize_inner_split_csvs(
        outer_train_path=outer_train_path,
        checkpoint_dir=checkpoint_dir,
        mode=split_mode,
        val_ratio=inner_val_ratio,
        seed=seed,
    )

    smiles_map_path = data_dir / "drug_smiles_map.pkl"
    semantic_emb_path = data_dir / "semantic_embeddings.pkl"
    cell_feature_path = data_dir / "cell_line_features.pkl"

    # 1) fit dataset
    fit_dataset = build_dataset_compat(
        csv_path=fit_train_csv,
        smiles_map_path=smiles_map_path,
        semantic_emb_path=semantic_emb_path,
        cell_feature_path=cell_feature_path,
        target_stats=None,
        cell_line_to_id=None,
    )

    shared_cell_line_to_id = getattr(fit_dataset, "cell_line_to_id", None)


    inner_val_dataset = build_dataset_compat(
        csv_path=inner_val_csv,
        smiles_map_path=smiles_map_path,
        semantic_emb_path=semantic_emb_path,
        cell_feature_path=cell_feature_path,
        target_stats=getattr(fit_dataset, "target_stats", None),
        cell_line_to_id=shared_cell_line_to_id,
    )


    outer_test_dataset = build_dataset_compat(
        csv_path=outer_test_path,
        smiles_map_path=smiles_map_path,
        semantic_emb_path=semantic_emb_path,
        cell_feature_path=cell_feature_path,
        target_stats=getattr(fit_dataset, "target_stats", None),
        cell_line_to_id=shared_cell_line_to_id,
    )

    batch_size = int(training_config.get("batch_size", 256))
    num_workers = int(training_config.get("num_workers", 4))

    fit_loader = DataLoader(
        fit_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        inner_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        outer_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )

    num_cell_lines = getattr(fit_dataset, "num_cell_lines", 1)
    num_motifs = getattr(fit_dataset, "num_motifs", 0)
    num_total_targets = getattr(fit_dataset, "num_total_targets", 0)
    adjusted_num_targets = num_total_targets + 1 if num_total_targets > 0 else 0

    model = SynAgentKGSynergy(
        hidden_dim=model_config.get("hidden_dim", 128),
        node_dim=get_node_dim(),
        edge_dim=get_edge_dim(),
        semantic_dim=fit_dataset.embedding_dim,
        num_cell_lines=num_cell_lines,
        use_cell_line=(num_cell_lines > 1),
        use_expression=getattr(fit_dataset, "use_expression", False),
        num_genes=getattr(fit_dataset, "num_genes", 19205),
        num_total_targets=adjusted_num_targets,
        use_kg_augmentation=model_config.get("use_kg_augmentation", False),
        pathway_matrix_path="data/processed/pathway_manager.pkl"
        if model_config.get("use_kg_augmentation")
        else None,
        use_motif_gnn=model_config.get("use_motif_gnn", False),
        motif_vocab_size=num_motifs,


        num_structural_layers=model_config.get("num_structural_layers", 3),
        num_heads=model_config.get("num_heads", 4),
        dropout=model_config.get("dropout", 0.1),
    )

    device = config.get("device", "cuda") if torch.cuda.is_available() else "cpu"

    pretrained_path = training_config.get("pretrained_path")
    if pretrained_path and Path(pretrained_path).exists():
        state = torch.load(pretrained_path, map_location="cpu")
        if "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=False)
        else:
            model.load_state_dict(state, strict=False)
        logger.info(f"Loaded pretrained weights from {pretrained_path}")

    if training_config.get("freeze_encoder", False):
        logger.info("Linear probing mode: freezing encoders.")
        for param in model.parameters():
            param.requires_grad = False

        if hasattr(model, "multi_task_head"):
            for param in model.multi_task_head.parameters():
                param.requires_grad = True

    logger.info(
        "Effective training config: "
        f"lr={training_config.get('lr', 1e-3)}, "
        f"weight_decay={training_config.get('weight_decay', 1e-5)}, "
        f"modality_dropout_prob={training_config.get('modality_dropout_prob', 0.2)}, "
        f"scheduler_type={training_config.get('scheduler_type', 'plateau')}, "
        f"warmup_epochs={training_config.get('warmup_epochs', 0)}, "
        f"use_ema={training_config.get('use_ema', False)}, "
        f"ema_decay={training_config.get('ema_decay', 0.9999)}, "
        f"grad_clip_norm={training_config.get('grad_clip_norm', 1.0)}, "
        f"use_contrastive={training_config.get('use_contrastive', False)}, "
        f"contrastive_weight={training_config.get('contrastive_weight', 0.1)}, "
        f"reg_weight={training_config.get('reg_weight', 10.0)}, "
        f"cls_weight={training_config.get('cls_weight', 1.0)}, "
        f"use_uncertainty_weighted_loss={training_config.get('use_uncertainty_weighted_loss', False)}, "
        f"inner_val_ratio={inner_val_ratio}, "
        f"num_workers={num_workers}"
    )

    trainer = Trainer(
        model=model,
        train_loader=fit_loader,
        val_loader=val_loader,
        device=device,
        lr=float(training_config.get("lr", 1e-3)),
        weight_decay=float(training_config.get("weight_decay", 1e-5)),
        modality_dropout_prob=float(training_config.get("modality_dropout_prob", 0.2)),
        scheduler_patience=int(training_config.get("scheduler_patience", 10)),
        scheduler_type=training_config.get("scheduler_type", "plateau"),
        warmup_epochs=int(training_config.get("warmup_epochs", 0)),
        num_epochs=int(training_config.get("num_epochs", 100)),
        use_ema=bool(training_config.get("use_ema", False)),
        ema_decay=float(training_config.get("ema_decay", 0.9999)),
        grad_clip_norm=float(training_config.get("grad_clip_norm", 1.0)),
        checkpoint_dir=checkpoint_dir,
        use_contrastive=bool(training_config.get("use_contrastive", False)),
        contrastive_weight=float(training_config.get("contrastive_weight", 0.1)),
        use_curriculum=bool(training_config.get("use_curriculum", False)),
        curriculum_stages=training_config.get("curriculum_stages"),
        curriculum_epochs=training_config.get("curriculum_epochs"),
        reg_weight=float(training_config.get("reg_weight", 10.0)),
        cls_weight=float(training_config.get("cls_weight", 1.0)),
        use_uncertainty_weighted_loss=bool(training_config.get("use_uncertainty_weighted_loss", False)),
    )

    # ====================
    # Train on fit + early stop on inner val
    # ====================
    trainer.train(
        num_epochs=int(training_config.get("num_epochs", 100)),
        early_stop_patience=int(training_config.get("early_stop_patience", 20)),
        early_stop_metric=training_config.get("early_stop_metric", "loss"),
    )

    # ====================
    # Final evaluation ONLY on outer test
    # ====================
    best_model_path = checkpoint_dir / "best_model.pt"
    if best_model_path.exists():
        trainer.load_checkpoint(best_model_path)
    else:
        logger.warning("best_model.pt not found, final evaluation will use current in-memory weights.")

    reg_preds, reg_targets, cls_preds, cls_targets = trainer.predict(test_loader)


    target_mean = float(getattr(fit_dataset, "target_mean", 0.0))
    target_std = float(getattr(fit_dataset, "target_std", 1.0))

    reg_preds_unscaled = reg_preds * target_std + target_mean
    reg_targets_unscaled = reg_targets * target_std + target_mean

    from scipy.stats import pearsonr
    from sklearn.metrics import mean_squared_error, roc_auc_score

    mse = mean_squared_error(reg_targets_unscaled, reg_preds_unscaled)
    rmse = np.sqrt(mse)

    try:
        pcc, _ = pearsonr(reg_targets_unscaled, reg_preds_unscaled)
    except Exception:
        pcc = 0.0

    try:
        auc = roc_auc_score(cls_targets, cls_preds)  # logits for AUC is acceptable
    except Exception:
        auc = 0.0

    cls_probs = 1.0 / (1.0 + np.exp(-cls_preds))

    metrics = {
        "RMSE": float(rmse),
        "PCC": float(pcc),
        "AUC": float(auc),
        "MSE": float(mse),
    }

    df_res = pd.DataFrame(
        {
            "y_true_reg": reg_targets_unscaled,
            "y_pred_reg": reg_preds_unscaled,
            "y_true_cls": cls_targets,
            "y_score_cls_logit": cls_preds,
            "y_prob_cls": cls_probs,
        }
    )
    df_res.to_csv(checkpoint_dir / "predictions.csv", index=False)

    with open(checkpoint_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    logger.info(f"Results saved to {checkpoint_dir}")


if __name__ == "__main__":
    main()
