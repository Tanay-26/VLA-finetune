"""Typed run configuration.

One YAML file fully determines a run: the data it reads, the architecture, the
training regime (LoRA or a baseline), the evaluation protocol and the W&B
destination.  Every run directory gets a copy of the config that produced it,
and the ablation sweep is nothing more than a list of overrides applied to a
base config.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    root: str = "data/pickplace"
    #: generate the dataset if `root` is empty
    auto_generate: bool = True
    n_train_episodes: int = 160
    n_val_episodes: int = 24
    n_test_episodes: int = 24
    episodes_per_file: int = 40
    image_size: int = 64
    max_steps: int = 60
    expert_noise: float = 0.0006
    #: DART-style perturbation applied to executed (not labelled) actions
    exploration_noise: float = 0.012
    max_text_tokens: int = 16
    n_action_bins: int = 256
    normalizer_percentile: float = 1.0
    augment: bool = True
    num_workers: int = 0
    seed: int = 0
    #: task distribution. Pre-training and fine-tuning use disjoint colour sets,
    #: so fine-tuning really is adapting to unseen objects and instructions.
    object_colors: list[str] = field(
        default_factory=lambda: ["red", "green", "blue", "yellow"]
    )
    target_colors: list[str] = field(default_factory=lambda: ["white", "black"])


@dataclass
class ModelConfig:
    image_size: int = 64
    patch_size: int = 8
    vision_hidden: int = 192
    vision_layers: int = 4
    vision_heads: int = 3
    lm_hidden: int = 256
    lm_layers: int = 4
    lm_heads: int = 4
    max_position_embeddings: int = 128
    dropout: float = 0.1
    freeze_vision: bool = False
    language_model_id: str | None = None


@dataclass
class LoraConfig:
    regime: str = "lora"                 # full | frozen | lora | head
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["c_attn"])
    train_vision: bool = False
    train_projector: bool = True


@dataclass
class TrainConfig:
    epochs: int = 6
    max_steps: int | None = None
    batch_size: int = 32
    lr: float = 3.0e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    grad_accum: int = 1
    log_every: int = 25
    eval_every: int = 150
    checkpoint_every: int = 150
    keep_checkpoints: int = 6
    seed: int = 0
    device: str = "auto"                 # auto | cpu | mps | cuda
    amp: bool = False
    #: checkpoint to start from (the pre-trained base VLA); None trains from scratch
    init_from: str | None = None


@dataclass
class EvalConfig:
    #: closed-loop rollouts, on seeds disjoint from the demonstrations
    n_rollouts: int = 40
    rollout_seed_offset: int = 10_000
    max_rollout_steps: int = 60
    batch_size: int = 64
    #: evaluate every saved checkpoint, not just the last one
    all_checkpoints: bool = True


@dataclass
class WandbConfig:
    enabled: bool = True
    #: offline needs no API key and writes to ./wandb; online needs WANDB_API_KEY
    mode: str = "offline"
    project: str = "vla-finetune-libero"
    entity: str | None = None
    group: str | None = None
    tags: list[str] = field(default_factory=list)
    dir: str = "runs/wandb"


@dataclass
class RunConfig:
    name: str = "baseline"
    out_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    # ---------------------------------------------------------------- paths
    def resolve(self, relative: str) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def data_root(self) -> Path:
        return self.resolve(self.data.root)

    @property
    def run_dir(self) -> Path:
        return self.resolve(self.out_dir) / self.name

    # -------------------------------------------------------------- loading
    @classmethod
    def from_yaml(cls, path: str | Path | None) -> RunConfig:
        if path is None:
            return cls()
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RunConfig:
        sections = {
            "data": DataConfig,
            "model": ModelConfig,
            "lora": LoraConfig,
            "train": TrainConfig,
            "eval": EvalConfig,
            "wandb": WandbConfig,
        }
        scalars = {"name", "out_dir"}
        unknown = set(raw) - set(sections) - scalars
        if unknown:
            raise ValueError(f"unknown config key(s): {sorted(unknown)}")
        kwargs: dict[str, Any] = {k: raw[k] for k in scalars if k in raw}
        for name, klass in sections.items():
            body = raw.get(name) or {}
            valid = {f.name for f in dataclasses.fields(klass)}
            bad = set(body) - valid
            if bad:
                raise ValueError(f"unknown key(s) in '{name}': {sorted(bad)}")
            kwargs[name] = klass(**body)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def dump(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        return path

    def with_overrides(self, overrides: dict[str, Any]) -> RunConfig:
        """Return a copy with ``section.key = value`` overrides applied.

        This is how the ablation sweep builds its run matrix from one base
        config, so a sweep entry is data rather than a new YAML file.
        """
        raw = self.to_dict()
        for dotted, value in overrides.items():
            if "." not in dotted:
                if dotted not in {"name", "out_dir"}:
                    raise ValueError(f"unknown top-level override '{dotted}'")
                raw[dotted] = value
                continue
            section, key = dotted.split(".", 1)
            if section not in raw or not isinstance(raw[section], dict):
                raise ValueError(f"unknown config section '{section}' in '{dotted}'")
            if key not in raw[section]:
                raise ValueError(f"unknown key '{key}' in section '{section}'")
            raw[section][key] = value
        return RunConfig.from_dict(raw)
