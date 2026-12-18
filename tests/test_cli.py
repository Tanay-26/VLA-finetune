"""End-to-end: the stages a user actually runs, on the smoke config."""
import json
from pathlib import Path

import pytest

from vla.ablations import Arm, aggregate, default_arms, format_table, run_sweep
from vla.cli import main
from vla.config import RunConfig
from vla.pipeline import build_data
from vla.report import build_report

FAST = str(RunConfig().resolve("configs/fast.yaml"))


def _args(tmp_path, *extra):
    return [
        "-c", FAST,
        "--data-root", str(tmp_path / "data"),
        "--out-dir", str(tmp_path / "runs"),
        "--device", "cpu",
        "--no-wandb",
        "-q",
        *extra,
    ]


def test_data_stage_writes_hdf5(tmp_path, capsys):
    assert main(["data", *_args(tmp_path)]) == 0
    files = list((tmp_path / "data").rglob("*.hdf5"))
    assert files, "no HDF5 files written"
    assert {p.parent.name for p in files} == {"train", "val", "test"}


def test_inspect_reports_statistics(tmp_path, capsys):
    assert main(["inspect", *_args(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "n_episodes" in out and "action_stats" in out


def test_train_then_eval(tmp_path):
    assert main(["train", *_args(tmp_path)]) == 0
    run_dir = tmp_path / "runs" / "fast"
    assert (run_dir / "history.json").exists()
    assert list((run_dir / "checkpoints").glob("step_*.pt"))
    assert main(["eval", *_args(tmp_path)]) == 0
    payload = json.loads((run_dir / "evaluation.json").read_text())
    assert payload["best"]["rollout"]["n_episodes"] == 4
    assert 0.0 <= payload["best"]["offline"]["token_accuracy"] <= 1.0
    assert payload["expert_reference"]["success_rate"] >= 0.5


def test_eval_without_training_is_explicit(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["eval", *_args(tmp_path)])
    assert exc.value.code == 2


def test_sweep_and_report(tmp_path):
    cfg = RunConfig.from_yaml(FAST)
    cfg.data.root = str(tmp_path / "data")
    cfg.out_dir = str(tmp_path / "runs")
    cfg.train.device = "cpu"
    cfg.wandb.enabled = False
    bundle = build_data(cfg, verbose=False)
    payload = run_sweep(
        cfg,
        arms=[Arm("lora r4", {"lora.regime": "lora", "lora.rank": 4}),
              Arm("head only", {"lora.regime": "head"})],
        seeds=(0,),
        bundle=bundle,
        verbose=False,
    )
    assert len(payload["records"]) == 2
    assert len(payload["summary"]) == 2
    assert all("success_rate_mean" in row for row in payload["summary"])
    assert "arm" in format_table(payload["summary"])

    paths = build_report(payload, cfg.run_dir, verbose=False)
    html = Path(paths["html"]).read_text()
    assert "data:image/png;base64," in html
    assert "LoRA ablations" in html
    assert Path(paths["summary"]).read_text().startswith("# LoRA ablation report")
    assert len(list(Path(paths["figures"]).glob("*.png"))) >= 4


def test_report_stage_needs_results(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["report", *_args(tmp_path)])
    assert exc.value.code == 2


def test_unknown_arm_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["ablate", *_args(tmp_path), "--arms", "prefix tuning"])
    assert exc.value.code == 2


def test_default_arms_cover_every_regime():
    labels = [a.label for a in default_arms()]
    assert "full fine-tune" in labels and "frozen decoder" in labels
    assert sum("lora" in label for label in labels) >= 3


def test_aggregate_orders_by_success():
    from vla.ablations import RunRecord

    def record(arm, success, seed):
        return RunRecord(
            arm=arm, seed=seed, run_name=f"{arm}{seed}",
            trainable_parameters=10, total_parameters=100, train_seconds=1.0,
            best={"rollout": {"success_rate": success}, "offline": {"token_accuracy": 0.5, "exact_match": 0.1}},
            final={"rollout": {"success_rate": success}},
            history={},
        )

    rows = aggregate([record("a", 0.2, 0), record("a", 0.4, 1), record("b", 0.9, 0)])
    assert rows[0]["arm"] == "b"
    assert rows[1]["success_rate_mean"] == pytest.approx(0.3)
    assert rows[1]["n_seeds"] == 2
