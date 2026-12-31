# CARMA on the shared Meta-World protocol: the keep-out-box study

This puts the decision layer (`carma_layer/`, see `docs/decision-layer.md`)
around a policy trained with the shared protocol, in a scenario where memory
and asking can change the outcome. It is a first table for both labs, and the
template for running the same study on a real arm.

All values marked *placeholder* in `training/metaworld/carma_study.yaml` are
not measurements. They are the layer's defaults or declared values, labelled
as such, and a real arm replaces them with measured ones (see the last section).

## 1. The scenario

Meta-World has no operator and no hazards, so the study adds one hazard the
policy cannot see: a **keep-out box** in gripper-position space. The operator
knows where it is; the policy does not.

| | |
|---|---|
| Hazard | A 5 cm cube per task (`carma_fitted.json`, `boxes`). The gripper entering it is a **zone violation** and ends the episode as a failure |
| Operator advice | `"keep out of box B: x 0.010 to 0.060, y ... m"`, given when asked near the box (within `advice_range_m`), sometimes volunteered once per episode, sometimes refused |
| Acting on advice | Every action of the chunk is **projected** out of the box: the next position target is moved to the nearest face of the box grown by a margin. Meta-World actions move a mocap target the gripper follows with a lag, so the projection works on that target; the margin absorbs the lag |
| Memory | The layer's spatial store: advice is stored with the gripper's (x, y) where it was given, and retrieved within `radius_m`. Memory starts empty for each run (one task, one seed set) and is kept across that run's 20 episodes |
| Decisions | One per action chunk: SmolVLA predicts 50 actions and all 50 are executed, so an episode has at most 10 decisions |

### Where the boxes go, and which tasks can have one

`python -m carma_metaworld.place_boxes` places each box by rule, from the
demonstrations the backbone never saw (26-50): the median gripper path, 40%
along it, moved sideways by the smallest offset at which Meta-World's
scripted expert, projected out of the box, keeps its success within 5 points
of its success without the box. A box that makes the task impossible would
measure nothing but the box.

Result on the ten protocol tasks, over the study's 60 start positions:

| Task | Offset | Expert success, no box | With box, projected | Unprojected expert enters the box |
|---|---|---|---|---|
| reach-v3 | 0 | 1.00 | 0.95 | 13/60 |
| drawer-open-v3 | 0 | 1.00 | 1.00 | 22/60 |
| door-open-v3 | 0 | 0.95 | 0.95 | 29/60 |
| hammer-v3 | 2.5 cm | 1.00 | 0.98 | 11/60 |
| assembly-v3 | 2.5 cm | 1.00 | 1.00 | 60/60 |
| push, pick-place, button-press, bin-picking, shelf-place | none feasible | | | |

For five tasks no candidate offset keeps the expert within 5 points: those
tasks cannot be in this study as defined. The projected expert never entered
a box (0 entries in all accepted placements).

## 2. Uncertainty from sampled chunks

SmolVLA's action expert is a flow-matching model: different noise gives
different chunks. The adapter (`carma_metaworld.policy.ChunkPolicy`) draws
K = 8 chunks per decision with noise from the run's NumPy generator, executes
the first, and reports their spread (the mean per-step standard deviation
across draws) through a logistic curve as the uncertainty `u` in [0, 1]. The
first draw is the one the policy would have produced alone, so the
`no_memory` condition is the base policy.

The curve is fitted by `python -m carma_metaworld.calibrate` on demonstrations
the backbone (N = 25) never saw:

- On every 8th frame of demonstrations 26-37 (fit) and 38-50 (test) of every
  task, draw K chunks from the recorded image and state.
- "Wrong" means the first draw's mean absolute error against the
  demonstration's next actions exceeds the median error of the fit half.
- Fit the logistic on the fit half only. Report the Brier score, expected
  calibration error, reliability bins and the ROC AUC of the raw spread on
  **both** halves, next to the Brier score of always predicting the base rate.

Calibration is claimed only if it holds on the test half. The fitted curve
and both halves' scores are written to `carma_fitted.json` (`calibration`)
and so enter the study hash.

## 3. Conditions

The five CARMA conditions and a plain threshold baseline, all on the same
backbone, tasks, start positions (reset seed `seed_set + i`) and operator
random stream:

| Condition | Arbiter |
|---|---|
| `no_memory` | always act: the base policy |
| `unconditional_retrieval` | always retrieve |
| `ask_only` | ask when uncertain, no memory |
| `carma` | cost-aware: act, retrieve or ask, whichever has the lowest expected time cost |
| `carma_no_hygiene` | the same without memory hygiene |
| `gain_threshold` | retrieve if the memory probe's gain is at least 0.5, else ask if `u` is at least 0.5, else act |

## 4. Time cost

Everything is priced in seconds:

| Quantity | Definition |
|---|---|
| `robot_s` | Steps executed times the control period (Meta-World: model timestep times frame skip, read from the environment) |
| `operator_s` | Sum of the operator's answer latencies. Latency is a declared log-normal distribution (median 8 s, sigma 0.4, *placeholder*); the cost model uses its mean |
| `recovery_s` | A fresh attempt (`max_steps` times the control period, measured) plus `reset_s`, the time to reset the scene after a violation (30 s, *placeholder*) |
| `time_cost_s` | `robot_s + operator_s + recovery_s` per violating episode |

## 5. How to run it

From a clean checkout with the protocol's environment and assets (README):

```powershell
$py = "python"   # the protocol environment's interpreter
& $py training/metaworld/grid.py --run 7                         # train and evaluate SmolVLA N=25, seed 1000
& $py -m carma_metaworld.place_boxes                             # CPU, about 8 minutes
& $py -m carma_metaworld.calibrate --out training/results/<date>_carma-calibration   # GPU
& $py -m carma_metaworld.run_study                               # GPU; resumable
& $py training/metaworld/report.py runs/carma/<hash>/*/*.json --by-task
```

`run_study` writes one results file per (task, condition, seed set) under
`runs/carma/<study hash>/`, skipping any that exist, so it can be stopped and
resumed. Each file holds one row of schema `carma-metaworld-result/2`, the
resolved study, the box and calibration it used, and every decision of every
episode (uncertainty, the three prices, what was retrieved, whether it asked
and how long the answer took).

### Results schema version 2

Version 2 adds to every row of version 1:

| Field | Meaning |
|---|---|
| `condition` | One of the six above (`policy_only` for rows converted from version 1) |
| `asks`, `retrieves` | Counts over the run's episodes |
| `zone_violations` | Episodes in which the gripper entered the box |
| `robot_s`, `operator_s`, `time_cost_s` | Section 4, summed over the run |
| `episode_violation` | Per episode, beside `episode_success` and `reset_seeds` |

`protocol_hash` in a version-2 row is the **study hash**: it covers
`carma_study.yaml`, `carma_fitted.json` and the base protocol's hash. Rows
with different hashes are not pooled. `report.py` pools by lab, setting,
model, N and condition: success and violations with Wilson 95% intervals,
asks, retrieves, operator and total time per episode with t intervals over runs.

A partner reproduces a row from `carma_study.yaml`, `carma_fitted.json`
and one commit: the hash is printed in every row, and a changed file is a
new hash.

## 6. On a real arm: what NTUST would measure

The study transfers to a real arm by replacing three declared values with
measured ones, and the keep-out box with a real region to avoid:

1. **Action scale.** Metres of gripper movement per unit of action per
   control step, and the control period in seconds. Meta-World uses 0.01 m
   per step at 80 Hz. The projection needs the scale to compute the next
   target; without it, the box cannot be enforced.
2. **Recovery time.** The time from a violation (or failed attempt) to a
   ready-to-retry scene: stop, return home, reset objects. Measure it
   over at least ten resets and report mean and spread. It sets
   `recovery_s` and dominates the price of acting while unsure.
3. **Operator answer time.** From the question being shown or spoken to
   the answer being received, over at least twenty questions, with the
   number of refusals or "don't know" answers. It sets the latency
   distribution and `operator_s`.

Also useful: how the operator states a region (a box in robot
coordinates, a named zone, a pointing gesture), since the advice format and
its parser (`carma_metaworld.keepout.Box.from_advice`) depend on it.
