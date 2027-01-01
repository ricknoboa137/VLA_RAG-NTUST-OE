# Meta-World protocol: Obuda x NTUST

One shared protocol to train and evaluate vision-language-action policies on
Meta-World, so that numbers from both labs can go in one table. The protocol
uses ten tasks, 10/25/50 demonstrations per task, ACT, SmolVLA and X-VLA,
three training seeds, 200 evaluation episodes and a frame-0-fixed evaluation.

The method follows NTUST's description: the README and `results/configs.csv`
of [Omamibebeom/Metaworld_training](https://github.com/Omamibebeom/Metaworld_training),
and their meeting slides of 2026-12-16. That repository has no licence, so
this one reimplements the method from its description and contains none of
its code.

How results are shared, the results format, the three settings (simulation,
the NTUST arm, the SO-101) and what we still need from NTUST are in
[`docs/metaworld-collaboration.md`](docs/metaworld-collaboration.md).

**Licence: pending.** No licence has been chosen for this repository yet.
Until one is added, all rights are reserved by the authors. Every dependency
and asset it uses is openly licensed (listed below).

## Layout

| Path | What it is |
|---|---|
| `training/metaworld/protocol.yaml` | Everything that defines a result. Its hash is in every results file |
| `training/metaworld/protocol.py` | Reads the protocol and the split, computes the hash, sets the offline environment |
| `training/metaworld/frame0_fix.py`, `check_frame0.py` | The frame-0 fix and the check that it works |
| `training/metaworld/make_splits.py` | Writes `training/splits/metaworld_r10.json` (the N = 10/25/50 episode lists) |
| `training/metaworld/make_dataset.py` | Builds the local clipped dataset from `lerobot/metaworld_mt50` and verifies it |
| `training/metaworld/make_base_models.py` | 1-camera, 4-D-state copies of the SmolVLA and X-VLA base checkpoints |
| `training/metaworld/train.py`, `evaluate.py` | Train one configuration, evaluate one checkpoint |
| `training/metaworld/grid.py` | The 27 runs in schedule order |
| `training/metaworld/results_schema.py`, `report.py` | The results format, and pooling with 95% intervals |
| `training/measure_train.py` | Runs `lerobot-train` in-process with a GPU memory cap and records speed and memory |
| `training/lerobot_fast_columns.py` | Fast action-chunk reads for LeRobot 0.6.1 (see Deviations) |
| `training/windows_compat.py` | Lets LeRobot's `checkpoints/last` link work on Windows without privileges |
| `training/record_results.py` | Copies result files into a dated `training/results/` folder with `env.json` |
| `training/requirements.in`, `requirements-win64.lock`, `conda-win64.lock` | The pinned environment |
| `scripts/fetch_training_assets.py` | The only network step: pinned weights and data into `assets/` |
| `kinematics/so101.py`, `docs/so101-kinematics.md`, `tests/test_so101_kinematics.py` | SO-101 forward kinematics and gripper-facing-down inverse kinematics: how a gripper-position action (x, y, z) becomes joint angles for the SO-101 setting |
| `speech/`, `scripts/listen.py`, `docs/speech.md`, `tests/test_speech_*.py` | Offline operator speech: microphone, transcription with safeguards, and a small command grammar (English and Spanish). Use it as it is or adapt it |
| `ros2/carma_voice/` | The same speech front end as a ROS 2 (Jazzy) node: WAV clips in over MQTT, text and intent out over MQTT and `/carma/operator/utterance`. See its README |
| `docs/carma-overview.md` | A short description of CARMA (act, retrieve or ask, priced in one currency) and what it would take to wrap a Meta-World policy with it |
| `carma_layer/`, `docs/decision-layer.md`, `tests/test_layer*.py` | The decision layer: act, retrieve advice or ask, priced in expected seconds. `build_layer(policy, operator)` wraps any policy. The cost model, memory, arbiters, a scripted operator, tests |
| `carma_metaworld/`, `training/metaworld/carma_study.yaml`, `carma_fitted.json`, `docs/carma-integration.md`, `tests/test_metaworld_*.py` | The decision layer on this protocol: the keep-out-box study (box placement, chunk-sampling uncertainty and its calibration, the study runner). Results use schema version 2 |
| `training/results/` | Recorded results (JSON) and `RESULTS.md` |

`assets/` (weights and data) and `runs/` (checkpoints and logs) are written by
the scripts and are not committed.

## Environment

Measured on Windows 11 with an 8 GB RTX 2000 Ada laptop GPU. Python 3.12 and
ffmpeg come from conda-forge; everything else is pip, pinned exactly.

```powershell
conda create --name metaworld-train --file training/conda-win64.lock
conda activate metaworld-train
python -m pip install -r training/requirements-win64.lock
```

| Component | Here (Obuda) | NTUST |
|---|---|---|
| LeRobot | 0.6.1 | 0.7.0 |
| torch | 2.10.0+cu128 | 2.15.0 |
| metaworld / mujoco | 3.0.0 / 3.3.0 | 3.0.0 / 3.3.0 |
| OS, rendering | Windows 11 native, MuJoCo's glfw/WGL offscreen | Ubuntu 24.04 on WSL2, EGL |
| GPU | RTX 2000 Ada laptop, 8 GB | RTX 4090, 24 GB |

Licences: LeRobot, SmolVLA, X-VLA, SmolVLM2, BART and the
`lerobot/metaworld_mt50` dataset are Apache-2.0; metaworld is MIT; mujoco is
Apache-2.0, and pulls in glfw (zlib) and PyOpenGL (BSD); the torchvision
ResNet18 weights are BSD-3-Clause.

## Commands

Run from the repository root, in the training environment:

```powershell
# Once: data and models (the only network use)
python scripts/fetch_training_assets.py metaworld_mt50      # 10 GB of the 46 GB, pinned revision
python scripts/fetch_training_assets.py resnet18_imagenet   # ACT's backbone, into assets/torch
python scripts/fetch_training_assets.py smolvla_base
python scripts/fetch_training_assets.py smolvlm2-500m-video-instruct
python scripts/fetch_training_assets.py xvla_base
python scripts/fetch_training_assets.py bart-large-tokenizer
python training/metaworld/make_splits.py        # training/splits/metaworld_r10.json (committed)
python training/metaworld/make_dataset.py       # assets/metaworld_r10_clip, then verifies it (12 min)
python training/metaworld/make_base_models.py   # assets/smolvla_base_mw, assets/xvla_base_mw
python training/metaworld/check_frame0.py --out training/results/2026-12-16_metaworld-protocol/frame0_check

# One configuration, then its evaluation
python training/metaworld/train.py --model act --n 50 --seed 1000
python training/metaworld/evaluate.py --run runs/metaworld/act_n50_s1000

# The 27-run grid: list it, or run one entry
python training/metaworld/grid.py
python training/metaworld/grid.py --run 0

# Pool results: success per model and N, with 95% intervals
python training/metaworld/report.py runs/metaworld/*/result.json
```

`train.py` and `evaluate.py` set the offline environment themselves
(`HF_HUB_OFFLINE`, `TORCH_HOME=assets/torch` and so on), so after the fetch
step nothing reaches the network.

### GPU memory cap

`train.py` caps PyTorch's allocator at 7.6 GiB (`--vram-limit-gib`). On
Windows, a run that needs more than the card holds does not fail: the driver
spills into shared system memory and the run continues several times slower.
With the cap it fails fast with out-of-memory, and is recorded as not fitting.
On a larger card, raise the cap to just under its capacity.

## What matches NTUST

- **Data.** `lerobot/metaworld_mt50`, 50 demonstrations per task. The local
  dataset keeps the first 50 of each task by `episode_index` and stays in the
  same LeRobot format. Actions are clipped to [-1, 1]; 23 127 of the 39 740
  frames had an action outside that range. All other fields are copied
  unchanged, and the images are PNG in both datasets, so the copy is lossless
  (`make_dataset.py` verifies it). The 9 failed scripted demonstrations are
  kept, as NTUST kept theirs.
- **Splits.** N = 10/25/50 are the first N episodes of each task, so smaller
  sets are subsets of larger ones. One model is trained on all ten tasks.
  Normalisation statistics come from all 500 episodes for every N, as in
  NTUST's runs.
- **Inputs and outputs.** One 480x480 camera, the 4-D state (end-effector xyz
  and gripper) and, for the VLAs, the instruction. The action is 4-D. ACT
  declares exactly these inputs, so the dataset's 39-D environment state is
  not used. SmolVLA and X-VLA start from copies of their base checkpoints that
  declare one camera and a 4-D state; the weights are unchanged. X-VLA fills
  its two missing views with blank, masked images.
- **Models and steps.** ACT from scratch with ImageNet ResNet18: 49 000 steps
  x 16. SmolVLA from `smolvla_base`, VLM frozen: 20 000 x 16. X-VLA from
  `xvla-base` in bfloat16, `action_mode=auto`: 18 000 x 8. Optimisers and
  schedules are LeRobot's defaults for each model, as in NTUST's commands.
- **Evaluation.** `lerobot-eval` on all ten tasks, 20 episodes each, at most
  500 steps. `--seed=1000` gives episode i of every task reset seed 1000 + i,
  so every model sees the same 200 start positions. The last checkpoint is
  evaluated.
- **The frame-0 fix** (`frame0_fix.py`). In metaworld 3.0.0 the second
  `reset_model()` call moves objects and goals without `mj_forward`, so frame 0
  shows stale positions. The fix calls the original reset, then `mj_forward`,
  then rebuilds the observation and renders frame 0 again. LeRobot and
  Meta-World are not modified. `check_frame0.py` covers all ten tasks x 20
  evaluation seeds:
  - Five tasks are affected: reach (up to 23.8 cm), push (15.4), pick-place
    (23.8), drawer-open (17.7) and assembly (29.2). NTUST measured up to 29.1
    cm, with box-close where we have push.
  - After the fix the shift is 0, and joint positions are unchanged.
  - Over 30 random-action steps, body positions agree to 7 micrometres (push)
    or 1e-11 m (the other tasks). The 7 micrometres is round-off: `mj_forward`
    leaves the solver's warm start different by about 1e-14, and contact
    amplifies it.

## Deviations, and why

These are also listed under `deviations` in `protocol.yaml`.

1. **LeRobot 0.6.1, not 0.7.0.** Three 0.6.1 behaviours that would make
   results or speed differ from 0.7.0 are corrected at run time, without
   modifying LeRobot:
   - *Action chunks decoded every camera image* of their rows. With images
     embedded in the dataset this made training data-bound: one ACT sample
     took 0.6 s instead of 6 ms, about 2 s per step. `measure_train.py
     --fast-columns` (`lerobot_fast_columns.py`) reads one column at a time,
     as 0.7.0 does. It returns identical samples (checked against the original
     reader). `train.py` always passes it.
   - *X-VLA got LIBERO's environment processors on every environment*, and
     their rotation conversion crashes on a 4-D action. `evaluate.py` applies
     them on LIBERO only, as 0.7.0 does.
   - *Asynchronous evaluation environments* use `forkserver`, which Windows
     lacks. The five environments of a batch are stepped in one process
     (`use_async_envs: false`). Episodes are seeded the same way, and this
     also guarantees the patched reset is the one used.
2. **push-v3 instead of box-close-v3**, following the ten tasks in NTUST's
   slides. Their README's runs used box-close.
3. **X-VLA trains with frozen Florence-2 encoders.** NTUST train all 879M
   parameters in 10.4 GiB. That does not fit in 8 GB at batch 8: out of
   memory in the first steps under the 7.6 GiB cap. With the vision and
   language encoders frozen, 311M parameters are trained at batch 8 in
   5.5 GiB. Same steps and batch, fewer trained weights. A lab with a larger
   card can run NTUST's setting by setting both `freeze_*_encoder` flags in
   `protocol.yaml` to false; that changes the protocol hash, as it should.
4. **Same steps x batch, not the same wall-clock.** NTUST aligned their runs
   to about 70 minutes on a 4090. We match their step counts and batch sizes,
   so each model sees the same number of samples. Runs here take 2 to 3.3 hours.
5. **Different hardware, so not bit-identical.** Seeds match, but numbers will
   not match NTUST's exactly: different GPU kernels, cuDNN autotuning, and
   about 0.02% of pixels differing between two renders of the same state on
   this OpenGL. Compare intervals, as NTUST themselves recommend.

## Measured on the 8 GB GPU (smoke runs, 2026-12-29)

Each model was trained for a few hundred steps at the protocol's batch size
and evaluated on all ten tasks x 2 episodes. The pipeline is verified end to
end; the success rates are not results. Speed is from LeRobot's per-step
timers after warm-up; memory is `max_memory_reserved` under the 7.6 GiB cap.

| Model | Trained / total | Batch | Steps/s here (NTUST) | Peak memory here (NTUST) | Full run here (NTUST) |
|---|---|---|---|---|---|
| ACT | 52M / 52M | 16 | 4.16 (11.75) | 3.67 GiB (3.7) | 49 000 steps: 3.3 h (70 min) |
| SmolVLA | 100M / 450M | 16 | 1.72 (4.82) | 3.73 GiB (3.5) | 20 000 steps: 3.2 h (69 min) |
| X-VLA, encoders frozen | 311M / 879M | 8 | 2.54 (4.4, all trained) | 5.54 GiB (10.4) | 18 000 steps: 2.0 h (68 min) |
| X-VLA, all trained (NTUST) | 879M / 879M | 8 | out of memory (4.4) | over 7.6 GiB (10.4) | not possible here (68 min) |

One full evaluation (200 episodes) takes 595 s for ACT and, scaled by the
smoke evaluations, about 15 min for SmolVLA and X-VLA. The 27-run grid is
about 77 h of training plus about 6 h of evaluation; the schedule is in
[`training/results/RESULTS.md`](training/results/RESULTS.md), 2026-12-29.

## Authors

Obuda University, with the NTUST team. Contributions from both labs go
through pull requests against this repository.
