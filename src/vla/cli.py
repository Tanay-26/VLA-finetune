"""Command line entry point: ``vla <stage>``.

    vla data       generate the LIBERO-format demonstration dataset
    vla inspect    dataset statistics: episodes, lengths, action ranges
    vla pretrain   train the base VLA on the pre-training task distribution
    vla train      fine-tune one configuration
    vla eval       score a run's checkpoints with the OpenVLA protocol
    vla ablate     the LoRA-versus-baseline sweep across seeds
    vla report     render figures and report.html from ablations.json
    vla all        pretrain -> ablate -> report
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .ablations import default_arms, run_sweep
from .config import RunConfig
from .data.libero_hdf5 import summarise_file
from .data.schema import describe
from .pipeline import build_data, ensure_dataset, evaluate_run, load_splits, train_run
from .report import build_report, build_report_from_file
from .utils import read_json


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", default=None, help="path to a YAML run config")
    p.add_argument("--name", default=None, help="override the run name")
    p.add_argument("--data-root", default=None, help="override data.root")
    p.add_argument("--out-dir", default=None, help="override out_dir")
    p.add_argument("--device", default=None, help="auto | cpu | mps | cuda")
    p.add_argument("--no-wandb", action="store_true", help="disable W&B tracking")
    p.add_argument("-q", "--quiet", action="store_true")


def _cfg(args: argparse.Namespace) -> RunConfig:
    cfg = RunConfig.from_yaml(args.config)
    if getattr(args, "name", None):
        cfg.name = args.name
    if getattr(args, "data_root", None):
        cfg.data.root = args.data_root
    if getattr(args, "out_dir", None):
        cfg.out_dir = args.out_dir
    if getattr(args, "device", None):
        cfg.train.device = args.device
    if getattr(args, "no_wandb", False):
        cfg.wandb.enabled = False
    return cfg


def cmd_data(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    files = ensure_dataset(cfg, verbose=not args.quiet)
    for split, paths in files.items():
        for p in paths:
            print(f"  {split:>5}: {p}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    episodes = load_splits(cfg, verbose=not args.quiet)
    for split, eps in episodes.items():
        if not eps:
            continue
        stats = describe(eps).to_dict()
        print(f"\n[{split}] {json.dumps(stats, indent=2)}")
    for path in sorted(cfg.data_root.rglob("*.hdf5"))[:3]:
        print(f"\n{json.dumps(summarise_file(path), indent=2)}")
    return 0


def cmd_pretrain(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    train_run(cfg, verbose=not args.quiet)
    print(f"[pretrain] base checkpoint(s) in {cfg.run_dir / 'checkpoints'}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    train_run(cfg, verbose=not args.quiet)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    payload = evaluate_run(cfg, verbose=not args.quiet)
    print(json.dumps(payload["best"], indent=2)[:1200])
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    arms = default_arms()
    if args.arms:
        wanted = {a.strip() for a in args.arms.split(",")}
        arms = [a for a in arms if a.label in wanted or a.slug() in wanted]
        if not arms:
            raise ValueError(
                f"no arms matched {sorted(wanted)}; "
                f"available: {[a.label for a in default_arms()]}"
            )
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [0, 1]
    bundle = build_data(cfg, verbose=not args.quiet)
    payload = run_sweep(cfg, arms=arms, seeds=seeds, bundle=bundle, verbose=not args.quiet)
    if args.report:
        build_report(payload, cfg.run_dir, verbose=not args.quiet)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    source = Path(args.results) if args.results else cfg.run_dir / "ablations.json"
    if not source.exists():
        raise FileNotFoundError(f"no sweep results at {source} - run `vla ablate` first")
    build_report_from_file(source, out_dir=source.parent, verbose=not args.quiet)
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    """Pre-train the base model, sweep the adaptation methods, render the report."""
    base_cfg = _cfg(args)
    pretrain_cfg = RunConfig.from_yaml(args.pretrain_config) if args.pretrain_config else None
    if pretrain_cfg is None:
        raise ValueError("`vla all` needs --pretrain-config (see configs/pretrain.yaml)")
    if getattr(args, "out_dir", None):
        pretrain_cfg.out_dir = args.out_dir
    if getattr(args, "device", None):
        pretrain_cfg.train.device = args.device
    if getattr(args, "no_wandb", False):
        pretrain_cfg.wandb.enabled = False

    from .train import resolve_checkpoint

    target = base_cfg.resolve(base_cfg.train.init_from or "")
    existing = None
    try:
        existing = resolve_checkpoint(target)
    except FileNotFoundError:
        existing = None
    if existing is not None and not args.force_pretrain:
        if not args.quiet:
            print(f"[all] reusing base checkpoint {existing}")
    else:
        if not args.quiet:
            print("[all] stage 1/3: pre-training the base VLA")
        train_run(pretrain_cfg, verbose=not args.quiet)
        resolve_checkpoint(target)   # raises if the path does not line up
    if not args.quiet:
        print("[all] stage 2/3: LoRA ablation sweep")
    args.report = False
    cmd_ablate(args)
    if not args.quiet:
        print("[all] stage 3/3: report")
    payload = read_json(base_cfg.run_dir / "ablations.json")
    build_report(payload, base_cfg.run_dir, verbose=not args.quiet)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vla",
        description="VLA fine-tuning pipeline for robotic manipulation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--version", action="version", version=f"vla {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, fn, help_ in (
        ("data", cmd_data, "generate the LIBERO-format dataset"),
        ("inspect", cmd_inspect, "dataset statistics"),
        ("pretrain", cmd_pretrain, "train the base VLA"),
        ("train", cmd_train, "fine-tune one configuration"),
        ("eval", cmd_eval, "score a run's checkpoints"),
        ("ablate", cmd_ablate, "LoRA-versus-baseline sweep"),
        ("report", cmd_report, "render the report"),
        ("all", cmd_all, "pretrain -> ablate -> report"),
    ):
        p = sub.add_parser(name, help=help_, description=help_)
        _add_common(p)
        if name in ("ablate", "all"):
            p.add_argument("--seeds", default=None, help="comma-separated, e.g. 0,1,2")
            p.add_argument("--arms", default=None, help="comma-separated arm labels")
            p.add_argument("--report", action="store_true", help="render the report after the sweep")
        if name == "all":
            p.add_argument("--pretrain-config", default=None, help="config for the base model")
            p.add_argument("--force-pretrain", action="store_true")
        if name == "report":
            p.add_argument("--results", default=None, help="path to ablations.json")
        p.set_defaults(func=fn)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
