# Screenshots

`make all` writes everything this folder is meant to show:

| source | suggested name here |
|---|---|
| `runs/finetune/report.html` (open in a browser, capture the tiles) | `report-overview.png` |
| `runs/finetune/figures/success_by_arm.png` | `success-by-arm.png` |
| `runs/finetune/figures/cost_vs_quality.png` | `cost-vs-quality.png` |
| `runs/finetune/figures/success_vs_checkpoint.png` | `success-across-checkpoints.png` |
| W&B workspace (after `make wandb-sync`) | `wandb-dashboard.png` |

`python scripts/render_episode.py` writes a filmstrip of one demonstration to
`docs/screenshots/episode-filmstrip.png`, which is the quickest way to show
what the policy sees.

Reference them from the top-level README:

```markdown
![Success by arm](docs/screenshots/success-by-arm.png)
```
