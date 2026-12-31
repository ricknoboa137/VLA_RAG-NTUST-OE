# Results

The record of every Meta-World protocol measurement. Newest first. Each entry
names its folder here, which holds the raw JSON, loss curves (CSV) and
`env.json` (commit, package versions, GPU, driver, asset revisions). Add
entries with `training/record_results.py`; never edit an old entry's numbers.
Correct a mistake in a new entry that says which one it supersedes.

Commit hashes in the files recorded before this repository existed refer to
the Obuda development repository, where these scripts were written; the code
they ran is the code here. `env.json` lists every asset of that repository's
fetch script, including some this protocol does not use.

Conventions: memory is `torch.cuda.max_memory_allocated()` (reserved in
brackets where measured), GiB. Throughput is the mean over LeRobot's per-step
timers after the first logged window, so model loading and the dataloader
warm-up are excluded.

---

## 2026-12-29: Meta-World shared protocol with NTUST, smoke runs and the 27-run schedule

Folder: [`2026-12-29_metaworld-smoke/`](2026-12-29_metaworld-smoke/)
(the frame-0 check is in [`2026-12-16_metaworld-protocol/`](2026-12-16_metaworld-protocol/))

Protocol `training/metaworld/protocol.yaml`, hash `006181150b97`; method in
`README.md` and `docs/metaworld-collaboration.md`. Ten tasks,
local dataset `local/metaworld_r10_clip` (500 episodes, 39 740 frames, 23 127
actions clipped to [-1, 1]), split `training/splits/metaworld_r10.json`. All
three models were trained at N=50, seed 1000, the protocol's batch size, for a
few hundred steps, and evaluated on all ten tasks x 2 episodes with the frame-0
fix. **These are pipeline checks, not results:** every file says `smoke: true`
and `report.py` refuses them without `--smoke`. Training at commit 001c582.
The X-VLA evaluation ran with the LIBERO-processor fix uncommitted (`dirty:
true`); that fix is commit cf823fc.

| Model | Steps x batch | Steps/s | Peak memory (reserved) | Loss first to last | Train wall | Smoke eval | Eval wall |
|---|---|---|---|---|---|---|---|
| ACT | 1000 x 16 | 4.16 | 2.89 (3.67) GiB | 10.51 to 1.71 | 299 s | 1/20 | 134 s |
| SmolVLA | 400 x 16 | 1.72 | 3.67 (3.73) GiB | 0.79 to 0.41 | 371 s | 2/20 | 213 s |
| X-VLA, encoders frozen | 300 x 8 | 2.54 | 5.21 (5.54) GiB | 0.62 to 0.25 | 232 s | 2/20 | 201 s |

- **Full X-VLA fine-tune (NTUST's setting, 879M trained) does not fit.** Batch
  8 under the 7.6 GiB cap ran out of memory in the first steps (7.31 GiB
  allocated, 256 s wall). Smaller batches were not tried: they would change
  the protocol's batch size, so the deviation is to freeze the encoders.
- **Full evaluation, 200 episodes:** 595 s with the ACT smoke checkpoint (27/200,
  264 resets corrected). The VLAs are slower per step: scaled by the smoke
  evaluations, about 15 min each for SmolVLA and X-VLA.
- **Projected full runs at these speeds:** ACT 49 000 steps 3.3 h, SmolVLA
  20 000 steps 3.2 h, X-VLA 18 000 steps 2.0 h. NTUST: about 70 min each on a
  4090.

Schedule for the 27 runs (`training/metaworld/grid.py`, one at a time; `--run K`):

| Entries | Seed | N | Runs | Training |
|---|---|---|---|---|
| 0-2 | 1000 | 50 | ACT, SmolVLA, X-VLA | 8.5 h |
| 3-5 | 1000 | 10 | same | 8.5 h |
| 6-8 | 1000 | 25 | same | 8.5 h |
| 9-17 | 1001 | 50, 10, 25 | same | 25.5 h |
| 18-26 | 1002 | 50, 10, 25 | same | 25.5 h |

About 77 h of training plus 27 evaluations (about 6 h), so about nine nights
at three runs a night. Entries 0-2 give NTUST's headline column first.

## 2027-01-01: decision layer on the protocol (keep-out-box study)

Folders: `2026-12-31_carma-calibration/`, `2027-01-01_carma-keepout/`. Method
and reading of the numbers: `docs/carma-integration.md`.

Base success, protocol evaluation, 20 episodes per task, seed 1000, on the
8 GB laptop GPU:

| Task | SmolVLA N=50 | SmolVLA N=25 |
|---|---|---|
| reach | 14 | 10 |
| push | 13 | 12 |
| pick-place | 16 | 14 |
| button-press | 20 | 20 |
| drawer-open | 20 | 20 |
| door-open | 18 | 18 |
| bin-picking | 16 | 14 |
| shelf-place | 5 | 6 |
| hammer | 3 | 5 |
| assembly | 10 | 6 |
| **All** | **135/200** | **125/200** |

Training wall time: N=50 4.3 h, N=25 5.0 h (other work shared the machine).

Study (N=25, 240 episodes per condition): zone violations 33.8% without the
layer, 22.1% with `carma`, 22.5% with `carma_no_hygiene`; success 44.6-47.5%
with no difference between conditions. Full table and limits in the doc.

