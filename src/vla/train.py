"""Fine-tuning loop: seeded, checkpointed and Weights & Biases tracked.

The loop itself is ordinary supervised learning - cross-entropy over seven
action tokens per transition - but three details exist specifically so that the
ablation table downstream means something:

1. **Everything is seeded** (:func:`vla.utils.set_seed`), including the
   DataLoader's shuffling generator, so two runs that differ only in LoRA rank
   really do differ only in LoRA rank.
2. **Checkpoints are written on a fixed step grid**, not only at the end, so
   the evaluation protocol can report "success rate across checkpoints" instead
   of a single end-of-training number that may be a lucky step.
3. **W&B defaults to offline mode**, which needs no API key: the run directory
   is self-contained and ``wandb sync`` can upload it later.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import RunConfig
from .data.dataset import VLATransitionDataset, make_dataloader
from .data.normalizer import ActionNormalizer
from .data.tokenizer import ActionTokenizer
from .models.lora import LoRASettings, apply_lora, parameter_report, save_adapter
from .models.vla import VLAModel, VLAModelConfig
from .utils import pick_device, set_seed, write_json


@dataclass
class TrainingHistory:
    steps: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_steps: list[int] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_token_accuracy: list[float] = field(default_factory=list)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    wall_clock_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "train_loss": self.train_loss,
            "val_steps": self.val_steps,
            "val_loss": self.val_loss,
            "val_token_accuracy": self.val_token_accuracy,
            "checkpoints": self.checkpoints,
            "wall_clock_s": self.wall_clock_s,
        }


def build_model(cfg: RunConfig, vocab_size: int) -> VLAModel:
    model_cfg = VLAModelConfig(
        image_size=cfg.model.image_size,
        patch_size=cfg.model.patch_size,
        vision_hidden=cfg.model.vision_hidden,
        vision_layers=cfg.model.vision_layers,
        vision_heads=cfg.model.vision_heads,
        lm_hidden=cfg.model.lm_hidden,
        lm_layers=cfg.model.lm_layers,
        lm_heads=cfg.model.lm_heads,
        max_position_embeddings=cfg.model.max_position_embeddings,
        dropout=cfg.model.dropout,
        vocab_size=vocab_size,
        max_text_tokens=cfg.data.max_text_tokens,
        n_action_bins=cfg.data.n_action_bins,
        language_model_id=cfg.model.language_model_id,
        freeze_vision=cfg.model.freeze_vision,
    )
    model = VLAModel(model_cfg)
    if cfg.train.init_from:
        load_base_weights(model, cfg.resolve(cfg.train.init_from))
    settings = LoRASettings(
        regime=cfg.lora.regime,
        rank=cfg.lora.rank,
        alpha=cfg.lora.alpha,
        dropout=cfg.lora.dropout,
        target_modules=tuple(cfg.lora.target_modules),
        train_vision=cfg.lora.train_vision,
        train_projector=cfg.lora.train_projector,
    )
    return apply_lora(model, settings)


def resolve_checkpoint(path: str | Path) -> Path:
    """Accept a checkpoint file, a run directory, or a checkpoints directory.

    Configs can then say ``init_from: runs/base`` instead of hard-coding
    ``step_001872.pt``, which changes whenever the schedule changes.
    """
    path = Path(path)
    if path.is_file():
        return path
    for candidate in (path / "checkpoints", path):
        if candidate.is_dir():
            files = sorted(candidate.glob("step_*.pt"))
            if files:
                return files[-1]
    raise FileNotFoundError(f"no checkpoint found at {path}")


def load_base_weights(model: VLAModel, path: str | Path) -> None:
    """Initialise from a pre-trained base VLA checkpoint.

    Loaded *before* LoRA is applied, so the adapters always wrap the pre-trained
    weights rather than a random decoder - which is the whole premise of
    parameter-efficient fine-tuning, and the reason the ablation is worth
    running at all.
    """
    path = resolve_checkpoint(path)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob["model_state"]
    if any(key.startswith("language_model.base_model.") for key in state):
        raise ValueError(
            f"{path} was saved from a LoRA run; initialise from a base "
            "(full fine-tune) checkpoint, or merge the adapters first"
        )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"{path} has unexpected parameters: {unexpected[:5]}")
    if missing:
        raise ValueError(f"{path} is missing parameters: {missing[:5]}")


def cosine_schedule(step: int, total: int, warmup: int) -> float:
    """Linear warmup then cosine decay to 10 % of the peak learning rate."""
    if total <= 0:
        return 1.0
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def evaluate_loss(
    model: VLAModel, loader: DataLoader, device: torch.device, max_batches: int | None = None
) -> dict[str, float]:
    """Teacher-forced loss and token accuracy - cheap, run during training."""
    model.eval()
    losses, correct, total = [], 0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(
            batch["image"], batch["text_ids"], batch["text_mask"], batch["action_tokens"]
        )
        losses.append(out.loss.detach().item())
        # logits at the position *before* each action token predict it
        n_act = batch["action_tokens"].shape[1]
        logits = out.logits[:, -n_act - 1 : -1, :]
        pred = logits.argmax(dim=-1)
        correct += int((pred == batch["action_tokens"]).sum())
        total += int(batch["action_tokens"].numel())
    model.train()
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "token_accuracy": correct / max(total, 1),
    }


class Trainer:
    """Owns the optimiser, the schedule, checkpointing and W&B logging."""

    def __init__(
        self,
        cfg: RunConfig,
        model: VLAModel,
        train_dataset: VLATransitionDataset,
        val_dataset: VLATransitionDataset | None,
        normalizer: ActionNormalizer,
        action_tokenizer: ActionTokenizer,
        device: torch.device | None = None,
        verbose: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = device or pick_device(cfg.train.device)
        self.model = model.to(self.device)
        self.normalizer = normalizer
        self.action_tokenizer = action_tokenizer
        self.verbose = verbose

        self.train_loader = make_dataloader(
            train_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            seed=cfg.train.seed,
            num_workers=cfg.data.num_workers,
            drop_last=False,
        )
        self.val_loader = (
            make_dataloader(
                val_dataset,
                batch_size=cfg.eval.batch_size,
                shuffle=False,
                num_workers=cfg.data.num_workers,
            )
            if val_dataset is not None
            else None
        )

        params = [p for p in self.model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("no trainable parameters - check the LoRA regime")
        self.optimizer = torch.optim.AdamW(
            params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )
        steps_per_epoch = max(len(self.train_loader) // max(cfg.train.grad_accum, 1), 1)
        self.total_steps = cfg.train.max_steps or steps_per_epoch * cfg.train.epochs
        self.warmup_steps = int(self.total_steps * cfg.train.warmup_ratio)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda s: cosine_schedule(s, self.total_steps, self.warmup_steps),
        )
        self.run_dir = cfg.run_dir
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.history = TrainingHistory()
        self._wandb = None

    # ------------------------------------------------------------- tracking
    def _init_wandb(self) -> None:
        if not self.cfg.wandb.enabled:
            return
        try:
            import wandb
        except ImportError:  # pragma: no cover - wandb is a hard dependency
            if self.verbose:
                print("[train] wandb not installed - skipping tracking")
            return
        wandb_dir = self.cfg.resolve(self.cfg.wandb.dir)
        wandb_dir.mkdir(parents=True, exist_ok=True)
        self._wandb = wandb.init(
            project=self.cfg.wandb.project,
            entity=self.cfg.wandb.entity,
            group=self.cfg.wandb.group,
            name=self.cfg.name,
            tags=list(self.cfg.wandb.tags),
            mode=self.cfg.wandb.mode,
            dir=str(wandb_dir),
            config=self.cfg.to_dict(),
            reinit=True,
        )

    def log(self, payload: dict[str, Any], step: int) -> None:
        if self._wandb is not None:
            self._wandb.log(payload, step=step)

    def finish(self, summary: dict[str, Any] | None = None) -> None:
        if self._wandb is not None:
            if summary:
                self._wandb.summary.update(summary)
            self._wandb.finish()
            self._wandb = None

    # ---------------------------------------------------------- checkpoints
    def save_checkpoint(self, step: int, metrics: dict[str, float] | None = None) -> Path:
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = self.ckpt_dir / f"step_{step:06d}.pt"
        torch.save(
            {
                "step": step,
                "model_state": self.model.state_dict(),
                "model_config": self.model.cfg.__dict__,
                "run_config": self.cfg.to_dict(),
                "metrics": metrics or {},
            },
            path,
        )
        save_adapter(self.model, self.ckpt_dir / f"adapter_step_{step:06d}")
        self.history.checkpoints.append(
            {"step": step, "path": str(path), "metrics": metrics or {}}
        )
        self._prune_checkpoints()
        return path

    def _prune_checkpoints(self) -> None:
        keep = self.cfg.train.keep_checkpoints
        if keep <= 0:
            return
        files = sorted(self.ckpt_dir.glob("step_*.pt"))
        for stale in files[:-keep]:
            stale.unlink(missing_ok=True)
            self.history.checkpoints = [
                c for c in self.history.checkpoints if c["path"] != str(stale)
            ]

    # ---------------------------------------------------------------- train
    def fit(self) -> TrainingHistory:
        cfg = self.cfg
        set_seed(cfg.train.seed)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._init_wandb()

        report = parameter_report(self.model)
        if self.verbose:
            print(
                f"[train] {cfg.name}: regime={cfg.lora.regime} "
                f"trainable={report['trainable_parameters']:,}/"
                f"{report['total_parameters']:,} "
                f"({report['trainable_fraction'] * 100:.2f}%) on {self.device}"
            )
        self.log({"parameters/trainable": report["trainable_parameters"]}, step=0)

        self.model.train()
        step = 0
        start = time.time()
        accum = max(cfg.train.grad_accum, 1)
        done = False
        for epoch in range(10_000):          # bounded by total_steps below
            if done:
                break
            for i, batch in enumerate(self.train_loader):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                out = self.model(
                    batch["image"],
                    batch["text_ids"],
                    batch["text_mask"],
                    batch["action_tokens"],
                )
                (out.loss / accum).backward()

                if (i + 1) % accum != 0:
                    continue

                if cfg.train.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        cfg.train.grad_clip,
                    )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                step += 1

                loss = out.loss.detach().item()
                self.history.steps.append(step)
                self.history.train_loss.append(loss)
                if step % cfg.train.log_every == 0:
                    self.log(
                        {
                            "train/loss": loss,
                            "train/lr": self.scheduler.get_last_lr()[0],
                            "train/epoch": epoch,
                        },
                        step=step,
                    )
                    if self.verbose:
                        print(
                            f"  step {step:>5}/{self.total_steps}  loss {loss:.4f}  "
                            f"lr {self.scheduler.get_last_lr()[0]:.2e}"
                        )

                if self.val_loader is not None and step % cfg.train.eval_every == 0:
                    metrics = evaluate_loss(self.model, self.val_loader, self.device)
                    self.history.val_steps.append(step)
                    self.history.val_loss.append(metrics["loss"])
                    self.history.val_token_accuracy.append(metrics["token_accuracy"])
                    self.log(
                        {
                            "val/loss": metrics["loss"],
                            "val/token_accuracy": metrics["token_accuracy"],
                        },
                        step=step,
                    )
                    if self.verbose:
                        print(
                            f"  step {step:>5}  val loss {metrics['loss']:.4f}  "
                            f"token acc {metrics['token_accuracy'] * 100:.1f}%"
                        )

                if step % cfg.train.checkpoint_every == 0:
                    self.save_checkpoint(step)

                if step >= self.total_steps:
                    done = True
                    break

        self.history.wall_clock_s = time.time() - start
        final_metrics = (
            evaluate_loss(self.model, self.val_loader, self.device)
            if self.val_loader is not None
            else {}
        )
        self.save_checkpoint(step, final_metrics)
        write_json(self.run_dir / "history.json", self.history.to_dict())
        write_json(self.run_dir / "parameters.json", report)
        self.cfg.dump(self.run_dir / "config.yaml")
        if self.verbose:
            print(
                f"[train] finished {step} steps in {self.history.wall_clock_s:.1f}s; "
                f"{len(self.history.checkpoints)} checkpoints kept"
            )
        return self.history


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> VLAModel:
    """Rebuild a model from a checkpoint written by :meth:`Trainer.save_checkpoint`."""
    path = Path(path)
    blob = torch.load(path, map_location=device or "cpu", weights_only=False)
    cfg = RunConfig.from_dict(blob["run_config"])
    model_cfg = VLAModelConfig(**blob["model_config"])
    model = VLAModel(model_cfg)
    if cfg.train.init_from:
        load_base_weights(model, cfg.resolve(cfg.train.init_from))
    settings = LoRASettings(
        regime=cfg.lora.regime,
        rank=cfg.lora.rank,
        alpha=cfg.lora.alpha,
        dropout=cfg.lora.dropout,
        target_modules=tuple(cfg.lora.target_modules),
        train_vision=cfg.lora.train_vision,
        train_projector=cfg.lora.train_projector,
    )
    model = apply_lora(model, settings)
    model.load_state_dict(blob["model_state"])
    if device is not None:
        model = model.to(device)
    model.eval()
    return model


def list_checkpoints(run_dir: str | Path) -> list[Path]:
    return sorted(Path(run_dir).glob("checkpoints/step_*.pt"))


def checkpoint_steps(paths: Sequence[Path]) -> list[int]:
    return [int(p.stem.split("_")[-1]) for p in paths]
