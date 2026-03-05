"""Training loop for MeshPose model."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.mesh_pose_model import MeshPoseModel
from ..data.dataset import MeshPoseDataset
from .losses import PoseLoss

logger = logging.getLogger(__name__)


class Trainer:
    """Handles training, validation, and checkpointing."""

    def __init__(self, config: dict):
        self.config = config
        tc = config["training"]
        self.device = torch.device(
            config["inference"]["device"]
            if torch.cuda.is_available()
            else "cpu"
        )

        # Model
        self.model = MeshPoseModel(config).to(self.device)

        # Loss
        self.criterion = PoseLoss(
            rotation_weight=tc["loss"]["rotation_weight"],
            position_weight=tc["loss"]["position_weight"],
            smoothness_weight=tc["loss"]["smoothness_weight"],
            mesh_deformation_weight=tc["loss"]["mesh_deformation_weight"],
        )

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=tc["learning_rate"],
            weight_decay=tc["weight_decay"],
        )

        # Scheduler
        self.epochs = tc["epochs"]
        self.warmup_epochs = tc["warmup_epochs"]
        self.gradient_clip = tc["gradient_clip"]

        if tc["scheduler"] == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs - self.warmup_epochs
            )
        else:
            self.scheduler = None

        self.best_val_loss = float("inf")

    def _collate_fn(self, batch: list[dict]) -> list[dict]:
        """Custom collate: variable topology means we process samples individually."""
        return batch

    def build_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        dc = self.config["data"]
        train_ds = MeshPoseDataset(
            dc["data_dir"], dc["max_vertices"], dc["max_bones"], split="train"
        )
        val_ds = MeshPoseDataset(
            dc["data_dir"], dc["max_vertices"], dc["max_bones"], split="val"
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=1,  # process one mesh at a time (variable topology)
            shuffle=True,
            collate_fn=self._collate_fn,
            num_workers=2,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            collate_fn=self._collate_fn,
            num_workers=2,
        )
        return train_loader, val_loader

    def _train_step(self, sample: dict) -> dict[str, float]:
        """Single training step on one sample."""
        self.model.train()

        # Move tensors to device
        dev = self.device
        predictions = self.model(
            vertices=sample["vertices"].to(dev),
            normals=sample["normals"].to(dev),
            mesh_edges=sample["mesh_edges"].to(dev),
            bone_positions=sample["bone_positions"].to(dev),
            bone_rest_matrices=sample["bone_rest_matrices"].to(dev),
            skeleton_edges=sample["skeleton_edges"].to(dev),
            skin_weights=sample["skin_weights"].to(dev),
            descriptions=[sample["description"]],
        )

        targets = {
            "rot_6d": sample["target_rot_6d"].to(dev),
            "positions": sample["target_positions"].to(dev),
        }

        losses = self.criterion(
            predictions,
            targets,
            skeleton_edges=sample["skeleton_edges"].to(dev),
            vertices=sample["vertices"].to(dev),
            skin_weights=sample["skin_weights"].to(dev),
            bone_rest_matrices=sample["bone_rest_matrices"].to(dev),
        )

        self.optimizer.zero_grad()
        losses["total"].backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
        self.optimizer.step()

        return {k: v.item() for k, v in losses.items()}

    @torch.no_grad()
    def _val_step(self, sample: dict) -> dict[str, float]:
        """Single validation step."""
        self.model.eval()
        dev = self.device

        predictions = self.model(
            vertices=sample["vertices"].to(dev),
            normals=sample["normals"].to(dev),
            mesh_edges=sample["mesh_edges"].to(dev),
            bone_positions=sample["bone_positions"].to(dev),
            bone_rest_matrices=sample["bone_rest_matrices"].to(dev),
            skeleton_edges=sample["skeleton_edges"].to(dev),
            skin_weights=sample["skin_weights"].to(dev),
            descriptions=[sample["description"]],
        )

        targets = {
            "rot_6d": sample["target_rot_6d"].to(dev),
            "positions": sample["target_positions"].to(dev),
        }

        losses = self.criterion(
            predictions,
            targets,
            skeleton_edges=sample["skeleton_edges"].to(dev),
        )

        return {k: v.item() for k, v in losses.items()}

    def train(self, checkpoint_dir: str = "./checkpoints"):
        """Full training loop."""
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        train_loader, val_loader = self.build_dataloaders()
        logger.info(
            f"Training: {len(train_loader)} train samples, "
            f"{len(val_loader)} val samples"
        )

        for epoch in range(self.epochs):
            # Training
            train_losses = {}
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.epochs} [train]")
            for batch in pbar:
                sample = batch[0]
                losses = self._train_step(sample)
                for k, v in losses.items():
                    train_losses.setdefault(k, []).append(v)
                pbar.set_postfix(loss=f"{losses['total']:.4f}")

            # Warmup scheduler
            if epoch >= self.warmup_epochs and self.scheduler:
                self.scheduler.step()

            # Validation
            val_losses = {}
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{self.epochs} [val]"):
                sample = batch[0]
                losses = self._val_step(sample)
                for k, v in losses.items():
                    val_losses.setdefault(k, []).append(v)

            # Log averages
            avg_train = {k: sum(v) / len(v) for k, v in train_losses.items()}
            avg_val = {k: sum(v) / len(v) for k, v in val_losses.items()} if val_losses else {}

            logger.info(
                f"Epoch {epoch+1}: "
                f"train_loss={avg_train.get('total', 0):.4f} "
                f"val_loss={avg_val.get('total', 0):.4f} "
                f"lr={self.optimizer.param_groups[0]['lr']:.2e}"
            )

            # Checkpoint best model
            val_total = avg_val.get("total", float("inf"))
            if val_total < self.best_val_loss:
                self.best_val_loss = val_total
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": val_total,
                    "config": self.config,
                }, checkpoint_dir / "best_model.pt")
                logger.info(f"  Saved best model (val_loss={val_total:.4f})")

            # Periodic checkpoint
            if (epoch + 1) % 10 == 0:
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "config": self.config,
                }, checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt")

        logger.info("Training complete.")
