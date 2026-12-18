"""LoRA wiring (PEFT) and the baselines it is compared against.

Four training regimes are supported, and the ablation sweep uses all of them:

``full``
    every parameter trainable - the strongest and most expensive baseline.
``frozen``
    the decoder is frozen and only the projector, vision tower and LM head
    train.  This is the "how much do we get for free" baseline; if LoRA cannot
    beat it, the adapters are not doing anything.
``lora``
    LoRA adapters on the decoder's attention (and optionally MLP) projections,
    everything else frozen except the projector, which has to train because it
    is randomly initialised and connects two otherwise unrelated modules.
``head``
    only the LM head trains - a floor.

Which modules LoRA attaches to is resolved by *suffix matching* against the
model's parameter names rather than hard-coded, so swapping GPT-2 for Llama
(``q_proj``/``v_proj``) is a config change.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model

#: sensible target-module names per architecture family
DEFAULT_TARGETS: dict[str, tuple[str, ...]] = {
    "gpt2": ("c_attn",),
    "gpt2_mlp": ("c_attn", "c_fc", "c_proj"),
    "llama": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "llama_mlp": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
}

REGIMES = ("full", "frozen", "lora", "head")


@dataclass
class LoRASettings:
    """Everything the ablation sweep varies."""

    regime: str = "lora"
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: Sequence[str] = field(default_factory=lambda: ("c_attn",))
    #: train the vision tower alongside the adapters
    train_vision: bool = False
    #: the projector is randomly initialised, so it almost always has to train
    train_projector: bool = True

    def validate(self) -> LoRASettings:
        if self.regime not in REGIMES:
            raise ValueError(f"unknown regime '{self.regime}'; valid: {list(REGIMES)}")
        if self.regime == "lora":
            if self.rank < 1:
                raise ValueError("LoRA rank must be >= 1")
            if not self.target_modules:
                raise ValueError("LoRA needs at least one target module")
        return self

    @property
    def label(self) -> str:
        if self.regime != "lora":
            return self.regime
        mods = "+".join(self.target_modules)
        return f"lora r{self.rank} a{self.alpha} [{mods}]"


def resolve_targets(model: nn.Module, wanted: Sequence[str]) -> list[str]:
    """Keep only target names that actually exist as modules in this model."""
    available = {name.split(".")[-1] for name, _ in model.named_modules()}
    present = [w for w in wanted if w in available]
    if not present:
        raise ValueError(
            f"none of the requested LoRA targets {list(wanted)} exist in this model; "
            f"available leaf modules include {sorted(available)[:12]}"
        )
    return present


def apply_lora(model, settings: LoRASettings):
    """Apply the requested training regime to a :class:`~vla.models.vla.VLAModel`."""
    settings.validate()

    if settings.regime == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        return model

    if settings.regime in ("frozen", "head"):
        for p in model.language_model.parameters():
            p.requires_grad_(False)
        if settings.regime == "head":
            for p in model.vision.parameters():
                p.requires_grad_(False)
            for p in model.projector.parameters():
                p.requires_grad_(False)
            for p in model.language_model.get_output_embeddings().parameters():
                p.requires_grad_(True)
        else:
            for p in model.language_model.get_output_embeddings().parameters():
                p.requires_grad_(True)
            # "frozen" freezes the *decoder*; the vision tower and the
            # randomly-initialised projector still have to learn
            for p in model.vision.parameters():
                p.requires_grad_(True)
            for p in model.projector.parameters():
                p.requires_grad_(True)
        return model

    # --- LoRA -------------------------------------------------------------
    targets = resolve_targets(model.language_model, settings.target_modules)
    peft_cfg = LoraConfig(
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=list(targets),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model.language_model = get_peft_model(model.language_model, peft_cfg)
    for p in model.vision.parameters():
        p.requires_grad_(bool(settings.train_vision))
    for p in model.projector.parameters():
        p.requires_grad_(bool(settings.train_projector))
    model.action_prompt.requires_grad_(True)
    return model


def parameter_report(model) -> dict[str, object]:
    """Trainable-parameter accounting, the headline cost metric of the sweep."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    by_part = {}
    for name in ("vision", "projector", "language_model"):
        module = getattr(model, name, None)
        if module is None:
            continue
        by_part[name] = {
            "total": sum(p.numel() for p in module.parameters()),
            "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
        }
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "trainable_fraction": float(trainable / total) if total else 0.0,
        "by_module": by_part,
    }


def save_adapter(model, path) -> str | None:
    """Persist LoRA adapters separately (a few hundred KB instead of a full model)."""
    lm = getattr(model, "language_model", None)
    if isinstance(lm, PeftModel):
        lm.save_pretrained(str(path))
        return str(path)
    return None
