"""Stage assembly: data -> datasets -> training -> evaluation.

Keeping this in one place means the CLI, the test-suite and the ablation sweep
all build a run the same way, and that training and evaluation cannot drift
apart in how they preprocess an observation or normalise an action.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import RunConfig
from .data.dataset import VLATransitionDataset, make_dataloader
from .data.libero_hdf5 import load_directory
from .data.normalizer import ActionNormalizer
from .data.schema import Episode, describe
from .data.synthetic import build_dataset
from .data.text import build_text_tokenizer
from .data.tokenizer import ActionTokenizer
from .envs.pickplace import all_instructions
from .evaluate import (
    CheckpointEvaluation,
    evaluate_checkpoints,
    evaluation_seeds,
    expert_reference,
)
from .train import Trainer, build_model, list_checkpoints
from .utils import pick_device, set_seed, write_json

SPLITS = ("train", "val", "test")


@dataclass
class DataBundle:
    """Everything downstream needs, built once per run."""

    episodes: dict[str, list[Episode]]
    datasets: dict[str, VLATransitionDataset]
    normalizer: ActionNormalizer
    action_tokenizer: ActionTokenizer
    text_tokenizer: Any
    vocab_size: int

    def summary(self) -> dict[str, Any]:
        return {
            split: describe(eps).to_dict() for split, eps in self.episodes.items() if eps
        }


def ensure_dataset(cfg: RunConfig, verbose: bool = True) -> dict[str, list[Path]]:
    """Generate the LIBERO-format dataset if it is not on disk yet."""
    root = cfg.data_root
    existing = {s: sorted((root / s).glob("*.hdf5")) for s in SPLITS}
    if all(existing[s] for s in ("train", "test")):
        if verbose:
            print(f"[data] using existing dataset at {root}")
        return existing
    if not cfg.data.auto_generate:
        raise FileNotFoundError(
            f"no dataset under {root} and data.auto_generate is false - "
            "point data.root at LIBERO HDF5 files or run `vla data`"
        )
    if verbose:
        print(f"[data] generating LIBERO-format dataset at {root}")
    return {
        k: [Path(p) for p in v]
        for k, v in build_dataset(
            root,
            n_train=cfg.data.n_train_episodes,
            n_val=cfg.data.n_val_episodes,
            n_test=cfg.data.n_test_episodes,
            seed=cfg.data.seed,
            image_size=cfg.data.image_size,
            max_steps=cfg.data.max_steps,
            noise=cfg.data.expert_noise,
            exploration_noise=cfg.data.exploration_noise,
            episodes_per_file=cfg.data.episodes_per_file,
            object_colors=cfg.data.object_colors,
            target_colors=cfg.data.target_colors,
            verbose=verbose,
        ).items()
    }


def load_splits(cfg: RunConfig, verbose: bool = True) -> dict[str, list[Episode]]:
    ensure_dataset(cfg, verbose=verbose)
    out: dict[str, list[Episode]] = {}
    for split in SPLITS:
        directory = cfg.data_root / split
        if not directory.exists() or not any(directory.glob("*.hdf5")):
            out[split] = []
            continue
        out[split] = load_directory(directory, image_size=cfg.data.image_size)
    if not out["train"]:
        raise FileNotFoundError(f"no training episodes under {cfg.data_root / 'train'}")
    return out


def build_data(cfg: RunConfig, verbose: bool = True) -> DataBundle:
    """Parse the dataset and build normaliser, tokenizers and torch datasets.

    The normaliser and the language vocabulary are fitted on the **training
    split only** and then written into the run directory, so evaluation and
    deployment reuse exactly the statistics training saw.
    """
    episodes = load_splits(cfg, verbose=verbose)
    normalizer = ActionNormalizer.fit(
        episodes["train"], percentile=cfg.data.normalizer_percentile
    )

    # The vocabulary covers the whole task family, not just this split's
    # instructions: a model pre-trained on red/green blocks must be able to
    # read "blue" at fine-tuning time without resizing its embedding table.
    tokenizer_dir = cfg.run_dir / "tokenizer"
    text_tokenizer = build_text_tokenizer(
        list(all_instructions()) + [ep.instruction for ep in episodes["train"]],
        save_path=tokenizer_dir,
    )
    # action tokens occupy the last `n_action_bins` ids of the vocabulary
    vocab_size = len(text_tokenizer) + cfg.data.n_action_bins
    action_tokenizer = ActionTokenizer(
        n_bins=cfg.data.n_action_bins, vocab_size=vocab_size
    )

    datasets: dict[str, VLATransitionDataset] = {}
    for split, eps in episodes.items():
        if not eps:
            continue
        datasets[split] = VLATransitionDataset(
            eps,
            normalizer=normalizer,
            action_tokenizer=action_tokenizer,
            text_tokenizer=text_tokenizer,
            max_text_tokens=cfg.data.max_text_tokens,
            augment=cfg.data.augment and split == "train",
            augment_seed=cfg.data.seed,
        )
    if verbose:
        for split, ds in datasets.items():
            print(
                f"[data] {split:>5}: {ds.n_episodes} episodes, {len(ds)} transitions, "
                f"gripper closed {ds.gripper_balance() * 100:.0f}% of the time"
            )
        print(
            f"[data] vocab {vocab_size} = {len(text_tokenizer)} language "
            f"+ {cfg.data.n_action_bins} action tokens"
        )
    return DataBundle(
        episodes=episodes,
        datasets=datasets,
        normalizer=normalizer,
        action_tokenizer=action_tokenizer,
        text_tokenizer=text_tokenizer,
        vocab_size=vocab_size,
    )


def train_run(
    cfg: RunConfig, bundle: DataBundle | None = None, verbose: bool = True
) -> tuple[DataBundle, Any]:
    """Train one configuration end to end and leave artefacts in the run dir."""
    set_seed(cfg.train.seed)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    bundle = bundle or build_data(cfg, verbose=verbose)

    bundle.normalizer.save(cfg.run_dir / "action_normalizer.json")
    write_json(cfg.run_dir / "dataset_summary.json", bundle.summary())
    write_json(
        cfg.run_dir / "action_tokenizer.json", bundle.action_tokenizer.describe()
    )

    model = build_model(cfg, vocab_size=bundle.vocab_size)
    trainer = Trainer(
        cfg=cfg,
        model=model,
        train_dataset=bundle.datasets["train"],
        val_dataset=bundle.datasets.get("val"),
        normalizer=bundle.normalizer,
        action_tokenizer=bundle.action_tokenizer,
        verbose=verbose,
    )
    history = trainer.fit()
    trainer.finish()
    return bundle, history


def evaluate_run(
    cfg: RunConfig,
    bundle: DataBundle | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the OpenVLA-style protocol over this run's checkpoints."""
    bundle = bundle or build_data(cfg, verbose=verbose)
    checkpoints = list_checkpoints(cfg.run_dir)
    if not checkpoints:
        raise FileNotFoundError(
            f"no checkpoints in {cfg.run_dir / 'checkpoints'} - train the run first"
        )
    if not cfg.eval.all_checkpoints:
        checkpoints = checkpoints[-1:]

    eval_split = "test" if "test" in bundle.datasets else "val"
    loader = make_dataloader(
        bundle.datasets[eval_split],
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )
    seeds = evaluation_seeds(cfg.eval.n_rollouts, cfg.eval.rollout_seed_offset)
    device = pick_device(cfg.train.device)

    if verbose:
        print(
            f"[eval] {len(checkpoints)} checkpoint(s), offline split '{eval_split}', "
            f"{len(seeds)} closed-loop episodes on seeds "
            f"{seeds[0]}..{seeds[-1]} ({device})"
        )
    evaluations: list[CheckpointEvaluation] = evaluate_checkpoints(
        checkpoints,
        loader=loader,
        normalizer=bundle.normalizer,
        action_tokenizer=bundle.action_tokenizer,
        text_tokenizer=bundle.text_tokenizer,
        seeds=seeds,
        image_size=cfg.data.image_size,
        max_steps=cfg.eval.max_rollout_steps,
        max_text_tokens=cfg.data.max_text_tokens,
        device=device,
        verbose=verbose,
        object_colors=cfg.data.object_colors,
        target_colors=cfg.data.target_colors,
    )
    best = max(
        evaluations, key=lambda e: (e.rollout.success_rate, e.offline.exact_match)
    )
    payload = {
        "run": cfg.name,
        "regime": cfg.lora.regime,
        "seed": cfg.train.seed,
        "eval_split": eval_split,
        "evaluation_seeds": seeds,
        "checkpoints": [e.to_dict() for e in evaluations],
        "best": best.to_dict(),
        "final": evaluations[-1].to_dict(),
        "expert_reference": expert_reference(
            seeds,
            cfg.data.image_size,
            cfg.eval.max_rollout_steps,
            object_colors=cfg.data.object_colors,
            target_colors=cfg.data.target_colors,
        ),
    }
    write_json(cfg.run_dir / "evaluation.json", payload)
    if verbose:
        print(
            f"[eval] best checkpoint: step {best.step}, "
            f"success {best.rollout.success_rate * 100:.1f}%, "
            f"token accuracy {best.offline.token_accuracy * 100:.1f}%"
        )
    return payload
