"""Render the ablation results as a self-contained HTML report (+ markdown)."""
from __future__ import annotations

import base64
import html
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .plots import make_all
from .utils import read_json, write_json

_CSS = """
:root{
  --surface-0:#f6f7f9; --surface-1:#ffffff; --border:#e5e7eb;
  --text-primary:#191919; --text-secondary:#666666;
  --series-1:#257de0; --series-2:#f47230; --series-3:#00b894;
}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-0);color:var(--text-primary);
  font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1060px;margin:0 auto;padding:40px 24px 72px}
header{border-bottom:1px solid var(--border);padding-bottom:20px;margin-bottom:28px}
h1{font-size:28px;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:19px;margin:38px 0 12px;letter-spacing:-.01em}
p{margin:0 0 12px;max-width:74ch}
.sub{color:var(--text-secondary);font-size:13px;margin:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:22px 0 8px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.tile .label{font-size:12px;color:var(--text-secondary);text-transform:uppercase;letter-spacing:.06em}
.tile .value{font-size:26px;font-weight:650;margin-top:6px;letter-spacing:-.02em}
.tile .note{font-size:12px;color:var(--text-secondary);margin-top:4px}
figure{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;
  padding:16px;margin:18px 0}
figure img{width:100%;height:auto;display:block}
figcaption{font-size:12.5px;color:var(--text-secondary);margin-top:10px}
table{width:100%;border-collapse:collapse;background:var(--surface-1);
  border:1px solid var(--border);border-radius:12px;overflow:hidden;font-size:13.5px}
th,td{padding:9px 12px;text-align:right;border-bottom:1px solid var(--border)}
th:first-child,td:first-child{text-align:left}
thead th{background:#fafbfc;font-weight:600;color:var(--text-secondary);
  text-transform:uppercase;font-size:11.5px;letter-spacing:.05em}
tbody tr:last-child td{border-bottom:none}
tbody tr:nth-child(even){background:#fcfcfd}
code{background:#f1f3f5;padding:1px 5px;border-radius:4px;font-size:12.5px}
.callout{background:var(--surface-1);border:1px solid var(--border);
  border-left:3px solid var(--series-1);border-radius:8px;padding:14px 16px;margin:16px 0;font-size:14px}
footer{margin-top:48px;padding-top:18px;border-top:1px solid var(--border);
  color:var(--text-secondary);font-size:12.5px}
"""


def _img(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def summary_table(summary: Sequence[dict[str, Any]]) -> str:
    return _table(
        ["adaptation method", "trainable params", "% of model", "success rate",
         "token accuracy", "exact match", "train time"],
        [
            [
                r["arm"],
                f"{r['trainable_parameters']:,}",
                f"{r['trainable_fraction'] * 100:.1f}%",
                f"{r['success_rate_mean'] * 100:.1f}% ± {r['success_rate_std'] * 100:.1f}",
                f"{r['token_accuracy_mean'] * 100:.1f}%",
                f"{r['exact_match_mean'] * 100:.1f}%",
                f"{r['train_seconds_mean']:.0f}s",
            ]
            for r in summary
        ],
    )


def write_markdown(payload: dict[str, Any], out_dir: Path) -> Path:
    summary = payload["summary"]
    lines = ["# LoRA ablation report\n"]
    expert = (payload.get("expert_reference") or {}).get("success_rate")
    lines.append(
        f"- arms: {len(payload['arms'])}, seeds: {payload['seeds']}, "
        f"total wall clock {payload['wall_clock_s'] / 60:.1f} min\n"
        + (f"- scripted-expert ceiling on the same seeds: {expert * 100:.0f}%\n"
           if expert is not None else "")
    )
    lines.append("| method | trainable | % | success | token acc | exact |")
    lines.append("|---|---|---|---|---|---|")
    for r in summary:
        lines.append(
            f"| {r['arm']} | {r['trainable_parameters']:,} | "
            f"{r['trainable_fraction'] * 100:.1f}% | "
            f"{r['success_rate_mean'] * 100:.1f}% ± {r['success_rate_std'] * 100:.1f} | "
            f"{r['token_accuracy_mean'] * 100:.1f}% | {r['exact_match_mean'] * 100:.1f}% |"
        )
    path = out_dir / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_html(payload: dict[str, Any], figures: Sequence[Path], out_dir: Path) -> Path:
    summary = payload["summary"]
    figs = {p.stem: p for p in figures}
    best = summary[0] if summary else {}
    full = next((r for r in summary if r["arm"] == "full fine-tune"), None)
    expert = (payload.get("expert_reference") or {}).get("success_rate")

    tiles = [
        ("Best method", str(best.get("arm", "-")),
         f"{best.get('success_rate_mean', 0) * 100:.1f}% success "
         f"(± {best.get('success_rate_std', 0) * 100:.1f} over seeds)"),
        ("Trainable parameters", f"{best.get('trainable_parameters', 0):,}",
         f"{best.get('trainable_fraction', 0) * 100:.1f}% of the model"),
        ("Runs", f"{len(payload['records'])}",
         f"{len(payload['arms'])} methods x {len(payload['seeds'])} seeds"),
        ("Sweep wall clock", f"{payload['wall_clock_s'] / 60:.0f} min",
         "train + closed-loop evaluation of every checkpoint"),
    ]
    if expert is not None:
        tiles.insert(
            2, ("Expert ceiling", f"{expert * 100:.0f}%",
                "scripted demonstrator on the same evaluation seeds")
        )
    tile_html = "".join(
        f'<div class="tile"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div>'
        f'<div class="note">{html.escape(note)}</div></div>'
        for label, value, note in tiles
    )

    def fig(name: str, caption: str) -> str:
        if name not in figs:
            return ""
        return (
            f'<figure><img alt="{html.escape(caption)}" src="{_img(figs[name])}">'
            f"<figcaption>{caption}</figcaption></figure>"
        )

    verdict = ""
    if full and best:
        ratio = full["trainable_parameters"] / max(best["trainable_parameters"], 1)
        gap = (best["success_rate_mean"] - full["success_rate_mean"]) * 100
        verdict = (
            f"The best method trains {ratio:.0f}x fewer parameters than full "
            f"fine-tuning and lands {gap:+.1f} percentage points from it on "
            f"closed-loop success."
        )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VLA fine-tuning - LoRA ablation report</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
<header>
  <h1>VLA fine-tuning: LoRA ablations</h1>
  <p class="sub">{len(payload['arms'])} adaptation methods &middot;
  seeds {payload['seeds']} &middot; evaluated at every checkpoint &middot;
  generated {time.strftime('%Y-%m-%d %H:%M')} &middot; vla v{__version__}</p>
</header>

<p>Every run starts from the same pre-trained base VLA and fine-tunes it on a task
distribution the base model never saw. Only the adaptation method changes. Models are
scored with the OpenVLA protocol: greedy action decoding, one action per step, and
closed-loop success over a fixed set of evaluation episodes that are disjoint from the
demonstrations - plus offline action metrics on held-out transitions.</p>

<div class="tiles">{tile_html}</div>
{f'<div class="callout">{html.escape(verdict)}</div>' if verdict else ''}

<h2>Results</h2>
{fig("success_by_arm", "Closed-loop success per adaptation method. Dots are individual seeds; the dashed line is the scripted expert on the same episodes.")}
{summary_table(summary)}

<h2>Cost versus quality</h2>
{fig("cost_vs_quality", "Trainable parameters against success rate. Points to the upper-left are the efficient choices.")}

<h2>Across checkpoints</h2>
{fig("success_vs_checkpoint", "Success rate at each saved checkpoint, one line per seed. Reporting only the last step would hide how noisy the trajectory is.")}
{fig("training_curves", "Fine-tuning loss by method (seed 0, smoothed).")}

<h2>Where the error is</h2>
{fig("per_dimension_error", "Mean absolute action error per dimension for the best method, in physical units, with per-dimension exact-token rates.")}
<p>Roll and pitch are constant in this planar task, so the normaliser flags them as
degenerate dimensions and every model scores them exactly - which is why
per-dimension numbers are reported rather than one aggregate.</p>

<footer>Generated by <code>vla report</code>. Closed-loop success is measured in the
proxy pick-and-place environment described in the README, not in the LIBERO simulator.
</footer>
</div></body></html>
"""
    path = out_dir / "report.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc)
    return path


def build_report(payload: dict[str, Any], out_dir: Path, verbose: bool = True) -> dict[str, Path]:
    out_dir = Path(out_dir)
    figures = make_all(payload, out_dir / "figures")
    paths = {
        "figures": out_dir / "figures",
        "summary": write_markdown(payload, out_dir),
        "html": write_html(payload, figures, out_dir),
        "metrics": write_json(out_dir / "ablations.json", payload),
    }
    if verbose:
        print(f"[report] {len(figures)} figures -> {paths['figures']}")
        print(f"[report] {paths['html']}")
    return paths


def build_report_from_file(path: str | Path, out_dir: Path | None = None, verbose: bool = True):
    payload = read_json(path)
    return build_report(payload, Path(out_dir or Path(path).parent), verbose=verbose)
