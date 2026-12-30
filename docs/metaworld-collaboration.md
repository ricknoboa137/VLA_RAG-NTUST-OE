# Meta-World protocol with NTUST: how results are shared

The NTUST team (Taiwan) and we run one manipulation protocol: ten Meta-World
tasks, one way of training and evaluating, in three settings. This page says
what each side has to hold fixed so that numbers from either lab can go in
one table. The code is in `training/metaworld/`. How to run it, the versions
and our deviations are in the repository's `README.md`.

## 1. One protocol file defines a result

Everything that changes a number is in `training/metaworld/protocol.yaml`:

- the dataset revision and the action clip;
- the task list, the N splits (10/25/50) and the training seeds;
- each model's starting checkpoint, flags, steps and batch size;
- the evaluation's seeds, episodes per task, step limit and the frame-0 fix.

No script takes a command-line flag that changes the science. The smoke-test
overrides (`--steps`, `--episodes-per-task`, `--tasks`) mark their output
`smoke`, and `report.py` refuses smoke results unless asked.

Every results file carries a `protocol_hash`: the first 12 hex digits of the
SHA-256 of the parsed protocol. The `deviations` notes are left out, so
rewording them keeps the hash. Results with different hashes are never
pooled. A partner reproduces our numbers from one file and one commit:

```powershell
$py = "python"   # the training environment's interpreter (README.md)
& $py scripts/fetch_training_assets.py metaworld_mt50
& $py training/metaworld/make_splits.py
& $py training/metaworld/make_dataset.py
& $py training/metaworld/train.py --model act --n 50 --seed 1000
& $py training/metaworld/evaluate.py --run runs/metaworld/act_n50_s1000
```

## 2. Results: one schema, to be matched to NTUST's

Each evaluated checkpoint writes `runs/metaworld/<run>/result.json`. The
schema is `carma-metaworld-result/1` (`training/metaworld/results_schema.py`).
The part both labs merge on is `rows`: a flat list with one row per task.

| Field | Meaning |
|---|---|
| `lab` | `obuda` or `ntust` |
| `setting` | `simulation`, `ntust_arm` or `so101` |
| `task` | Meta-World task name, e.g. `reach-v3` |
| `model` | `act`, `smolvla` or `xvla` |
| `n_demos` | Demonstrations per task: 10, 25 or 50 |
| `train_seed` | Training seed: 1000, 1001 or 1002 |
| `eval_seed` | First reset seed; episode i uses `eval_seed + i` |
| `successes`, `episodes`, `success_rate` | Per task; rate = successes / episodes |
| `train_wall_s`, `eval_wall_s` | Wall-clock time of the run, seconds |
| `protocol_hash` | See section 1 |
| `smoke` | `true` for shortened test runs |

Each row also lists `episode_success` and `reset_seeds`, so results can be
compared episode by episode. The rest of the file is provenance: the commit,
whether the tree was dirty, package versions, the training speed and memory,
and how many resets went through the frame-0 fix.

`training/metaworld/report.py` pools any set of results files into the table
NTUST use: success pooled over seeds, with a 95% interval and the lowest and
highest seed.

**This schema is a proposal.** NTUST already publish per-task success
counts with one row per configuration (their `results/runs*.csv`), and
`eval_info.json` files from `lerobot-eval`. **We ask NTUST for the format they
want to keep**. We will match it, or add a converter, rather than ask them to
adopt ours. The schema version goes up when it changes.

## 3. The data stays in LeRobot's format

The demonstrations are `lerobot/metaworld_mt50` (Apache-2.0), pinned to one
revision. Our local copy (`make_dataset.py`) keeps that format, LeRobot dataset
v3.0, with the same features, names and units. Only two things differ: only
the ten tasks' 500 episodes are kept, and actions are clipped to [-1, 1].
Each side can train on the other's data without conversion. Real-arm data from
either lab should be recorded in the same format, with the same 4-D action
(xyz movement and gripper) and the task instruction as the episode's task.
NTUST's slides propose the same for their arm.

## 4. Three settings, one protocol

| Setting | Arm | Action per step | Status |
|---|---|---|---|
| Simulation | Meta-World Sawyer, 7 joints | x, y, z movement and gripper: 4 numbers in [-1, 1] | Running (this page) |
| NTUST arm | 3 joints, gripper always down | The same 4 numbers (NTUST: planned) | NTUST's side |
| SO-101 | 5 joints and gripper | The same 4 numbers, turned into joint targets on the robot | Planned adapter |

In Meta-World an action moves the gripper's position target by
`action_scale` = 1/100 m per unit per step (metaworld 3.0.0), with 5 physics
substeps per step.

**The SO-101 adapter (planned, not built).** It turns a 4-D action into a
gripper-down position target: the current grasp position plus the scaled xyz
movement. A gripper-down inverse-kinematics solver for the SO-101 (in our development
code, not part of this repository) solves it into the five joint angles, seeded with the current joint vector. The
gripper command goes to the jaw. Until it is built, the SO-101 results come
from its own joint-space policies and cannot be pooled with the 4-D ones.

## 5. What we take from NTUST, and what we need from them

NTUST's repository (`Omamibebeom/Metaworld_training`) has **no licence**. So
we only read its README and its table of commands, and reimplement the method
from that description. No code is copied from it, and none should be. If they
add an open licence, sharing code becomes possible.

What we need from NTUST:

1. **The final task list.** We use their slides' ten tasks: reach, push,
   pick-place, button-press, drawer-open, door-open, bin-picking, shelf-place,
   hammer, assembly. Their README runs used box-close in place of push.
2. **The action scale on their arm.** How one unit of the 4-D action maps to
   millimetres per step, and the control rate. Then the real arms can match
   Meta-World's 1 cm per unit, or both can declare their own.
3. **Evaluation seeds.** Confirm `--seed=1000`, 20 episodes per task: reset
   seeds 1000 to 1019, the same 200 start positions for every model.
4. **Their results file format** (section 2), so we write ours to match.
5. **Any protocol change** (chunk length, failed demonstrations, statistics
   from the N-split only), so both labs change `protocol.yaml` at the same time.

## 6. Where results live

Each lab keeps its runs. Results files that go in a report are copied into
`training/results/<date>_<name>/`, and the dated entry goes in
`training/results/RESULTS.md`. How NTUST get access to this repository is
still open: a collaborator invite, or a separate shared repository for the
protocol and results only.
