# VLA Fine-Tuning Pipeline for Robotic Manipulation

A complete vision-language-action (VLA) fine-tuning pipeline: it parses
**LIBERO-format demonstrations** with variable-length episodes into one schema,
**normalises 7-DoF end-effector actions per dimension**, discretises them into
action tokens the way OpenVLA does, fine-tunes a VLA with **LoRA** adapters, and
benchmarks those adapters against full and frozen baselines using the
**OpenVLA evaluation protocol** — seeded, checkpoint-by-checkpoint, tracked in
**Weights & Biases**.

**PyTorch · HuggingFace Transformers · PEFT · Weights & Biases**

> **Measured status.** The pipeline runs end to end and the training signal is
> real — a full fine-tune reaches 54.6 % action-token accuracy and 97.3 %
> gripper accuracy on held-out episodes — but **closed-loop success is still
> 0 %**, so the LoRA-versus-baseline table below is not yet filled in. The
> cause is diagnosed, not guessed: a same-scale CNN reads end-effector and
> object positions off the rendered frame to ~0.015 m, while this repository's
> plain ViT tower manages only 0.030-0.060 m in `y`, which is larger than the
> 0.055 m grasp radius. The fix under test is a convolutional stem feeding the
> ViT (hybrid ViT), which halves that error at equal cost. See
> [Known limitations](#known-limitations).

---

## Problem statement

A pretrained VLA knows how to turn "pick up the blue block" into robot actions
in general, but not on *your* robot, *your* objects or *your* camera. Adapting
it is the whole job, and the practical question is how much of the model you
have to touch: full fine-tuning is the strongest and the most expensive, and
LoRA is the standard answer — but "LoRA is fine" is a claim that needs
measuring, per task, against honest baselines.

This project is that measurement, end to end:

1. a **base VLA** is pre-trained on one task distribution (red and green blocks
   on the white pad),
2. it is then **fine-tuned on an unseen distribution** (blue and yellow blocks
   on the black pad — new objects, new instructions, scarce data),
3. every adaptation method is scored with the **same protocol, the same fixed
   evaluation episodes, and several seeds**, at every checkpoint.

---

## Features

- **LIBERO HDF5 parser** that handles what real files actually do: variable
  episode lengths, observation keys that differ between suites, `T+1`
  observation frames for `T` actions, `demo_10` sorting after `demo_9`, and
  instructions that live in `problem_info`, in per-demo attributes, or only in
  the filename.
- **One episode schema** with validation that fails loudly, so a malformed
  demonstration cannot quietly become a silent training bug.
- **Per-dimension action normalisation** on training-split percentiles (q01/q99,
  OpenVLA-style), with the binary gripper passed through as a sign and
  degenerate dimensions detected rather than divided by zero.
- **OpenVLA-style action tokenisation**: 256 uniform bins per dimension mapped
  onto the last 256 ids of the language model's vocabulary, so predicting an
  action *is* next-token prediction.
- **A real VLA architecture** built from HuggingFace components — ViT vision
  tower → MLP projector → causal LM decoder — with vision entering as
  `inputs_embeds` and loss applied only at the seven action positions.
- **PEFT LoRA wiring** with target modules resolved by name against the model
  (so GPT-2 → Llama is a config change), plus `full`, `frozen` and `head`
  baselines.
- **Seeded training** with cosine schedule and warmup, gradient accumulation and
  clipping, checkpointing on a fixed step grid, and W&B logging that defaults to
  **offline** (no API key needed).
- **The OpenVLA evaluation protocol**: greedy decoding constrained to action
  tokens, one action per step, closed-loop success over a fixed seed set
  disjoint from training, scored at *every* checkpoint — plus offline metrics
  (token accuracy, exact match, per-dimension error in metres and radians).
- **Ablation sweep** over adaptation methods × seeds, aggregated into a table, a
  figure set and a self-contained HTML report.

---

## Architecture

```
          image (2 camera panels)            "pick up the blue block ..."
                   │                                      │
            ViT vision tower                      word-level tokenizer
          (HF ViTModel, local cfg)                        │
                   │                                      │
            MLP projector ──────► [ vision tokens ][ text tokens ][ACT][ a1..a7 ]
                                                   │
                                      causal LM decoder (HF)
                                                   │
                              logits over vocab = language ∪ 256 action bins
                                                   │
                           argmax (constrained to action ids) → 7 tokens
                                                   │
                     de-tokenise → de-normalise → 7-DoF end-effector action
```

| OpenVLA | here | why it is the same idea |
|---|---|---|
| SigLIP + DINOv2 encoders | one `ViTModel` | patch-token image features |
| MLP projector into LM space | `Linear → GELU → Linear → LayerNorm` | same role, same place |
| Llama-2 7B decoder | `GPT2LMHeadModel` from a local config | causal LM over a prefix |
| 256 action bins overwriting the rarest LM tokens | last 256 ids of this vocabulary | action = next-token prediction |
| LoRA on the decoder | PEFT LoRA on resolved target modules | identical mechanism |

The decoder is small and built from a **local** config so the whole pipeline
runs offline and deterministically. `model.language_model_id` switches it to any
HuggingFace causal LM — including `openvla/openvla-7b` — in one line; that path
is implemented but needs a download and a GPU, so it is not exercised here (see
*Known limitations*).

### Three decisions that decide whether this works

**1. The observation has to contain what the action depends on.**
With a single overhead camera the policy reached 0.01 m mean action error and
still never closed the gripper once: height was only encoded in marker size, the
measured `dz` error was 0.03 m, and the end effector never got within grasping
distance. Adding a side panel (x–z) to the frame — the same reason LIBERO ships
`agentview` *and* `eye_in_hand` — fixed the observability problem rather than
the learning rate.

**2. Labels must be predictable from the observation.**
An earlier expert wrote random wrist rotations into three of the seven
dimensions, which no policy can predict; another version aimed the wrist at the
cube, whose bearing flips wildly on arrival. Both show up as a hard accuracy
ceiling on those dimensions (43 % at convergence). The expert now servos towards
the pad — a stable heading — and the wrist angle is drawn into the frame, so the
dimension is learnable.

**3. Behaviour cloning needs off-distribution states.**
A policy trained only on the expert's own trajectories has never seen the states
its own small errors produce. Demonstrations are therefore collected
DART-style: the **executed** action carries extra noise, while the **recorded
label** is the expert's clean correction for the state the arm actually reached.

Each of these is a measured failure that changed the design, not a hyperparameter
that was tuned.

---

## Folder structure

```
vla-finetune-libero/
├── configs/
│   ├── pretrain.yaml        # stage 1: base VLA, red/green blocks on the white pad
│   ├── finetune.yaml        # stage 2: blue/yellow blocks on the black pad
│   └── fast.yaml            # smoke config used by CI
├── src/vla/
│   ├── config.py            # typed run config (dataclasses + YAML + overrides)
│   ├── data/
│   │   ├── schema.py        # the Episode schema and its validation
│   │   ├── libero_hdf5.py   # LIBERO HDF5 reader/writer
│   │   ├── synthetic.py     # demonstration generator (writes the same layout)
│   │   ├── normalizer.py    # per-dimension action normalisation
│   │   ├── tokenizer.py     # action discretisation into LM tokens
│   │   ├── text.py          # the language tokenizer
│   │   └── dataset.py       # torch Dataset, collation, episode-level splits
│   ├── models/
│   │   ├── vla.py           # ViT + projector + causal LM over action tokens
│   │   └── lora.py          # PEFT wiring and the full/frozen/head baselines
│   ├── envs/pickplace.py    # closed-loop evaluation environment + scripted expert
│   ├── train.py             # seeded training loop, checkpoints, W&B
│   ├── evaluate.py          # offline metrics + closed-loop rollouts
│   ├── ablations.py         # the sweep and its aggregation
│   ├── pipeline.py          # stage assembly
│   ├── plots.py / report.py # figures and the HTML report
│   └── cli.py               # the `vla` entry point
├── scripts/                 # render_episode.py, clean.py
├── tests/                   # pytest suite (unit + end-to-end CLI)
├── Dockerfile, Makefile, pyproject.toml, requirements.txt
└── .github/workflows/ci.yml
```

---

## Installation

Python 3.10+. No GPU required (Apple Silicon MPS and CUDA are used when
available), no credentials, no network access at run time.

```bash
git clone <your-repo-url>
cd vla-finetune-libero

make dev          # creates .venv and installs with test extras
# or
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Environment variables

Everything runs with **none** of them set. `.env.example` documents each one and
what it unlocks:

| variable | needed for |
|---|---|
| `WANDB_API_KEY`, `WANDB_ENTITY` | pushing runs to wandb.ai. Unset ⇒ offline mode, written to `runs/wandb/`; `make wandb-sync` uploads later |
| `HF_TOKEN` | only if `model.language_model_id` points at a gated hub model (e.g. `openvla/openvla-7b`) |
| `LIBERO_DATASET_ROOT` | training on the real LIBERO HDF5 files instead of the generated ones |
| `PYTORCH_ENABLE_MPS_FALLBACK` | Apple Silicon, if an op is missing on MPS |

### Data

There is no database: the pipeline's persistent state is HDF5 demonstration
files, checkpoints and JSON metrics, all keyed by run name and all regenerable.

`vla data` writes the demonstration set in the LIBERO layout. To use the **real**
LIBERO benchmark instead, point `data.root` at a directory of LIBERO HDF5 files
and set `data.auto_generate: false` — the parser, the normaliser, the tokenizer,
training and the offline metrics all work unchanged (see *Known limitations*
for what closed-loop evaluation needs).

---

## Running it

```bash
make fast        # every stage end to end on a tiny config (~1 min)
make all         # the full experiment: pretrain -> ablate -> report
make report      # re-render figures and report.html
open runs/finetune/report.html
```

Stage by stage:

```bash
vla data     -c configs/pretrain.yaml     # generate LIBERO-format demonstrations
vla inspect  -c configs/finetune.yaml     # episode lengths, action ranges, instructions
vla pretrain -c configs/pretrain.yaml     # stage 1: the base VLA
vla train    -c configs/finetune.yaml     # fine-tune one configuration
vla eval     -c configs/finetune.yaml     # score every checkpoint
vla ablate   -c configs/finetune.yaml --seeds 0,1 --report
vla report   -c configs/finetune.yaml
```

Useful flags: `--device cpu|mps|cuda`, `--no-wandb`, `--arms "lora r8,full fine-tune"`,
`--seeds 0,1,2`, `-q`.

### Output

```
runs/finetune/
├── report.html              # self-contained, every figure embedded
├── ablations.json           # every number behind the report
├── summary.md
├── figures/*.png
└── finetune_<arm>_s<seed>/
    ├── checkpoints/step_*.pt + adapter_step_*/   # LoRA adapters saved separately
    ├── history.json, parameters.json, evaluation.json
    ├── action_normalizer.json, action_tokenizer.json, tokenizer/
    └── config.yaml          # the exact config that produced this run
```

---

## Evaluation protocol

Offline metrics, on held-out transitions with teacher forcing:

| metric | what it catches |
|---|---|
| `token_accuracy` | fraction of the 7 action tokens predicted exactly |
| `exact_match` | fraction of transitions where all 7 are right |
| `per_dimension_accuracy` | reported per dimension, because a planar task leaves roll and pitch constant and an aggregate would hide that |
| `mae_physical` | error per dimension in metres and radians |
| `gripper_accuracy` | the binary dimension on its own — it decides whether the task succeeds |

Closed-loop metrics, the OpenVLA protocol:

- greedy decoding, constrained to the action-token ids, one action per step, no
  action chunking;
- a **fixed** set of evaluation seeds (offset 10 000), disjoint from the
  demonstration seeds and identical for every checkpoint and every arm;
- `success_rate`, `grasp_rate`, `mean_steps`, final object-to-target distance;
- scored at **every checkpoint**, so the table reports the best checkpoint and
  the final one rather than hoping the last step was a good one;
- the **scripted expert** is run on the same seeds as a ceiling.

Episodes are rolled out in lockstep batches purely for speed; a test asserts
that batching changes no episode's outcome.

---

## Testing

```bash
make test        # the full suite
make lint        # ruff
```

The suite covers, among other things:

- **the parser** against malformed and unusual files: missing cameras, missing
  actions, `T+1` observation frames, instructions only in the filename,
  `demo_10` ordering, non-LIBERO HDF5;
- **the normaliser**: round-trip exactness inside the percentile band, gripper
  passthrough, degenerate dimensions, outlier resistance, save/load;
- **the action tokenizer**: round-trip error bounded by half a bin, clamping of
  out-of-range ids, reserved-id placement;
- **the dataset**: episode-level splitting, seeded shuffling, and that
  closed-loop inference preprocessing is byte-for-byte what training used;
- **the model**: loss only on action positions, decoding constrained to action
  ids, KV-cached decoding identical to uncached;
- **LoRA**: each regime trains the parameter set it claims to, rank and MLP
  targets change the count, unknown targets are reported;
- **training**: loss actually falls, checkpoints round-trip, `init_from`
  refuses a LoRA checkpoint;
- **evaluation**: fixed seeds, deterministic rollouts, batching does not change
  outcomes, the expert reaches the ceiling;
- **end to end**: `vla data`, `inspect`, `train`, `eval`, a two-arm sweep and the
  rendered report.

---

## Docker

```bash
make docker-build
make docker-run       # the smoke pipeline, no network needed
```

The image is CPU-only on purpose; swap the base image for the CUDA PyTorch image
to train on a GPU.

---

## Known limitations

- **Closed-loop evaluation runs in a proxy environment, not the LIBERO
  simulator.** The real suites need robosuite plus the benchmark's task assets
  (a multi-GB download, and a GPU for the full 500-episode protocol). The proxy
  keeps everything the pipeline is tested on — language-conditioned goals,
  7-DoF continuous actions with a binary gripper, image observations,
  variable-length episodes, a success criterion only closed-loop behaviour can
  satisfy — but a success rate here is **not** a LIBERO number and is not
  comparable to published ones.
- **The demonstrations are generated, not human.** They come from a scripted
  expert with noise injection. Real LIBERO HDF5 files parse and train through
  the same code path; only the generator is bypassed.
- **The decoder is small and randomly initialised, then pre-trained here.**
  It is not a 7B model with internet-scale language pretraining, so the LoRA
  result should be read as "on this base model and this task", not as a
  statement about OpenVLA-7B. The hub path (`model.language_model_id`) is
  implemented and exercised by configuration, but running it needs a download
  and a GPU.
- **Two action dimensions are constant** (roll and pitch) because the task is
  planar; the normaliser flags them, and per-dimension metrics make the freebie
  visible rather than hiding it in an aggregate.
- **The policy does not yet complete the task closed-loop.** Offline metrics
  are healthy (54.6 % token accuracy, 97.3 % gripper accuracy, `dz` error
  0.016 m) but rollout success is 0 %: `dx`/`dy` token accuracy sits at
  11-14 %, and the per-dimension training loss on those dimensions equals the
  uniform-distribution value over 256 bins. A localisation probe isolates the
  vision tower as the cause rather than the data or the camera resolution. The
  evaluation protocol, the sweep and the reporting all work and are exercised
  by tests; what they currently measure is a policy that fails.
- **Seeds, not confidence intervals.** The table reports mean and spread over a
  handful of seeds; with runs this short that is enough to see which differences
  are real, but it is not a statistical test.

## Future improvements

- Swap in a real pretrained backbone (`openvla/openvla-7b` or a small Llama) and
  re-run the identical sweep on a GPU — the only change is one config line.
- Wire up the real LIBERO suites through a `LiberoEnv` adapter with the same
  interface as the proxy environment, and report LIBERO-Spatial/Object/Goal
  success rates.
- Action chunking (predict k steps per forward pass), which is the single
  biggest lever on closed-loop stability in recent VLA work.
- QLoRA / 4-bit base weights, and a DoRA arm, to extend the cost axis of the
  sweep.
- An observation-history input, so the policy is not purely reactive.

---

## Screenshots

`make all` produces everything worth showing; `python scripts/render_episode.py`
writes a filmstrip of one demonstration. See
[docs/screenshots/README.md](docs/screenshots/README.md).

```markdown
![Success by method](docs/screenshots/success-by-arm.png)
![Cost versus quality](docs/screenshots/cost-vs-quality.png)
![What the policy sees](docs/screenshots/episode-filmstrip.png)
```

## License

MIT — see [LICENSE](LICENSE).
