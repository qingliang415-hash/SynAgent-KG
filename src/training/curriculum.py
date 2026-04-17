import logging
from typing import List, Optional

import torch.nn as nn

logger = logging.getLogger(__name__)


class CurriculumTrainer:

    def __init__(
        self,
        model: nn.Module,
        stages: Optional[List[str]] = None,
        stage_epochs: Optional[List[int]] = None
    ):
        self.model = model
        self.stages = stages or ['structure', 'semantic', 'full']
        self.stage_epochs = stage_epochs or [10, 10, 80]

        if len(self.stages) != len(self.stage_epochs):
            raise ValueError("stages和stage_epochs长度必须一致")

        self.current_stage_idx = 0
        self.current_stage = self.stages[0]
        self.epochs_in_current_stage = 0

    def get_current_stage(self) -> str:
        return self.current_stage

    def get_stage_epochs(self) -> int:
        return self.stage_epochs[self.current_stage_idx]

    def setup_stage(self, stage_name: str):
        logger.info(f"切换到训练阶段: {stage_name}")

        if stage_name == 'structure':

            self._freeze_towers(['semantic', 'target'])
            self._unfreeze_towers(['structural', 'cell_line'])
            logger.info("已冻结: semantic_tower, target_tower")
            logger.info("已解冻: structural_tower, cell_line_tower")

        elif stage_name == 'semantic':

            self._freeze_towers(['structural', 'cell_line'])
            self._unfreeze_towers(['semantic', 'target'])
            logger.info("已冻结: structural_tower, cell_line_tower")
            logger.info("已解冻: semantic_tower, target_tower")

        elif stage_name == 'full':

            self._unfreeze_all()
            logger.info("已解冻所有模块，进入全量微调阶段")

        else:
            raise ValueError(f"未知的训练阶段: {stage_name}")

    def _freeze_towers(self, tower_names: List[str]):
        for name in tower_names:
            tower = self._get_tower(name)
            if tower is not None:
                for param in tower.parameters():
                    param.requires_grad = False

    def _unfreeze_towers(self, tower_names: List[str]):
        for name in tower_names:
            tower = self._get_tower(name)
            if tower is not None:
                for param in tower.parameters():
                    param.requires_grad = True

    def _unfreeze_all(self):
        for param in self.model.parameters():
            param.requires_grad = True

    def _get_tower(self, tower_name: str) -> Optional[nn.Module]:
        name_mapping = {
            'structural': 'structural_tower',
            'semantic': 'semantic_tower',
            'target': 'target_tower',
            'cell_line': 'cell_line_tower'
        }

        attr_name = name_mapping.get(tower_name)
        if attr_name is None:
            return None

        return getattr(self.model, attr_name, None)

    def should_advance_stage(self) -> bool:
        if self.current_stage_idx >= len(self.stages) - 1:
            return False

        return self.epochs_in_current_stage >= self.stage_epochs[self.current_stage_idx]

    def advance_stage(self):
        if self.current_stage_idx < len(self.stages) - 1:
            self.current_stage_idx += 1
            self.current_stage = self.stages[self.current_stage_idx]
            self.epochs_in_current_stage = 0
            self.setup_stage(self.current_stage)
            return True
        return False

    def on_epoch_end(self):
        self.epochs_in_current_stage += 1

        if self.should_advance_stage():
            if self.advance_stage():
                logger.info(f"进入新阶段: {self.current_stage}")

    def get_trainable_params_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
