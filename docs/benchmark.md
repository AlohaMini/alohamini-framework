# AlohaMini-Bench (`benchmark2pro`)

**English** | [简体中文](zh-CN/benchmark.md)

Activate the `alohamini` environment before running commands. Live real-robot runs require a calibrated robot Host and a native checkpoint (or custom `--policy module:factory`). Offline scoring, whiteboard verification, and report generation work without robot hardware.

| Goal | Command | Output |
|---|---|---|
| Run live benchmark evaluation | `alohamini evaluate --benchmark2pro ...` | LeRobot v3 dataset + `results.jsonl` / `summary.{csv,md,xlsx}` |
| Inspect frozen 36+4 cards | `alohamini benchmark list` | Card IDs, tiers, perturbation axes, time limits, setup |
| Inspect built-in `T_demo` / `L_demo` | `alohamini benchmark refs` | Official reference table (`assets/demo_refs_v1.json`) |
| Export cards to YAML / JSON | `alohamini benchmark export-suite --output cards.yaml` | Portable suite specification |
| Compute T2 whiteboard ink clearance | `alohamini benchmark clearance ...` | Ink clearance ratio `r` and optional debug PNG |
| Score a saved real or sim dataset | `alohamini benchmark score-dataset DATASET --annotations ANN.jsonl --output OUT` | Merged `results.jsonl` + `summary.{csv,md,xlsx}` |
| Backfill or correct a single card | `alohamini benchmark add-result OUT --model-name M --card ID --stage S4 ...` | Upserted record + refreshed tables |
| Merge multiple models into one leaderboard | `alohamini benchmark report A/results.jsonl B/results.jsonl --xlsx-output all.xlsx` | Combined Markdown, JSON, and 3-sheet Excel |

## Suite Overview (`benchmark2pro-v1`)

`benchmark2pro-v1` freezes **36 universal cards** across 6 tasks (`L0=3` in-distribution, `L1=2` mild out-of-distribution, `L2=1` strong out-of-distribution per task) plus **4 language-conditioned semantic (`S`) cards** (`T1-S-01`, `T1-S-02`, `T5-S-01`, `T5-S-02`) for VLA / WAM policies (**40 cards total**).

Official demonstration references (`T_demo` and dimensionless active-joint path length `L_demo`, calibrated across 682 real 30 Hz episodes) are bundled in `src/alohamini/benchmark/assets/demo_refs_v1.json` and loaded automatically. End users do not need to run `calibrate-demo`.

| Task | Name | Capability | Active Groups (DoF) | `T_demo` | `H_max` | Built-in `L_demo` | Cards |
|---|---|---|---|---:|---:|---:|---|
| `T1` | Tabletop Pick-and-Place | Basic generalization | `arm_left`, `arm_right` (7) | 5.6 s | 45 s | 3.1473 | 6 + 2 `S` |
| `T2` | Whiteboard Wiping | Active perception | `arm_left`, `arm_right`, `lift_axis` (8) | 29.0 s | 60 s | 8.2993 | 6 |
| `T3` | Tangram Insertion | Fine manipulation | `arm_left`, `arm_right` (7) | 48.4 s | 90 s | 16.5359 | 6 |
| `T4` | Mobile Floor Retrieval | Mobility & environment | `arm_left`, `arm_right`, `base` (16) | 46.9 s | 90 s | 11.8122 | 6 |
| `T5` | Bimanual Block Sorting | Task understanding | `arm_left`, `arm_right` (14) | 17.8 s | 90 s | 16.2136 | 6 + 2 `S` |
| `T6` | Mug Rack Hanging | Spatial perception | `arm_left`, `arm_right`, `lift_axis` (8) | 20.5 s | 60 s | 4.9210 | 6 |

Desktop-only subsets (`--benchmark-desktop-only`) select `T1`, `T3`, and `T5` (18 universal + 4 semantic cards). For non-language policies such as ACT, pass `--benchmark-no-semantic` to skip `S` cards.

## Live Real-Robot Evaluation

### Single-task screening (`K = 1`)

```bash
alohamini evaluate \
  --host 192.168.2.2 \
  --robot_model alohamini2pro \
  --policy.path ~/Alohamini_workspace/runs/act_pickup/checkpoint \
  --device cuda --fps 30 \
  --benchmark2pro \
  --model-name ACT \
  --benchmark-tasks T1 \
  --benchmark-no-semantic \
  --benchmark-output ~/Alohamini_workspace/logs/bench_ACT
```

### Multi-repeat formal evaluation (`K = 2` or `3`, Mean ± SD)

```bash
alohamini evaluate \
  --host 192.168.2.2 \
  --robot_model alohamini2pro \
  --policy.path ~/Alohamini_workspace/runs/smolvla_all/checkpoint \
  --device cuda --fps 30 \
  --benchmark2pro \
  --model-name SmolVLA \
  --benchmark-tasks T1 T2 T3 \
  --benchmark-repeats 3 \
  --benchmark-order card \
  --benchmark-output ~/Alohamini_workspace/logs/bench_SmolVLA
```

- `--benchmark-repeats K` repeats each selected card `K` times (`round_index = 1..K`).
- `--benchmark-order card` (default) finishes all `K` repeats on the current card before moving on, minimizing physical prop resets; `--benchmark-order round` runs full sweeps across cards.
- If `--benchmark-tasks`, `--benchmark-cards`, `--benchmark-desktop-only`, and `--benchmark-suite` are all omitted in interactive mode, the runner displays an interactive task picker instead of stepping blindly through all 6 workcells.

### Switching tasks and models

- **Multi-task checkpoint (SmolVLA / π0.5 / OpenWAM)**: loaded once per run. Each card automatically updates `policy.task` to the card prompt, and interactive mode pauses cleanly when switching between physical tasks (e.g. `T1 -> T3`) so you can swap props.
- **Single-task checkpoints (e.g. one ACT checkpoint per task)**: run one command per task while pointing to the **same `--benchmark-output` and `--model-name`**. Existing scored rows are preserved and merged via `(model_name, round_index, card_id)` upsert rather than overwritten.
- **Comparing multiple models**: either share one `--benchmark-output` with distinct `--model-name` values, or merge separate runs afterward with `alohamini benchmark report`.

### Key benchmark flags on `alohamini evaluate`

| Flag | Default | Purpose |
|---|---|---|
| `--benchmark2pro` | off | Enable benchmark2pro card runner, trajectory extraction, and auto-reporting |
| `--model-name NAME` | checkpoint name | Policy label in reports and Excel leaderboards |
| `--benchmark-tasks T1 ...` | interactive picker | Restrict run to specific tasks (`T1`–`T6`) |
| `--benchmark-tiers L0 ...` | all | Restrict run to specific tiers (`L0`, `L1`, `L2`, `S`) |
| `--benchmark-cards ID ...` | all | Run specific card IDs (e.g. `T1-L0-01 T1-L0-02`) |
| `--benchmark-no-semantic` | off | Skip `S` cards (for non-language checkpoints) |
| `--benchmark-desktop-only` | off | Run desktop tasks `T1`, `T3`, `T5` only |
| `--benchmark-repeats K` | `1` | Repeats per card (`K >= 2` enables `Mean ± SD`) |
| `--benchmark-order` | `card` | `card` (finish `K` repeats per card) or `round` (interleaved sweeps) |
| `--auto-reset` / `--no-auto-reset` | `--auto-reset` | Smoothly restore arms + lift via `alohamini.fixed.restore()` to the captured startup pose before episode 2+ (and retract arms on T2 before live board CV) |
| `--benchmark-resume` | off | Skip `(model_name, round_index, card_id)` already recorded in `results.jsonl` or `pending_annotations.jsonl` |
| `--benchmark-non-interactive` | off | Unattended mode; never fabricates `S4` or partial `S2` (see below) |
| `--benchmark-output DIR` | workspace log dir | Directory for JSONL / CSV / MD / XLSX and whiteboard debug images |
| `--benchmark-suite FILE` | built-in 40 cards | Custom YAML/JSON card suite |
| `--benchmark-refs FILE` | built-in refs | Optional `demo_refs.json` override |
| `--whiteboard-camera NAME` | auto (`forward`) | Camera used for T2 whiteboard clearance |
| `--whiteboard-roi x,y,w,h` | full frame | Optional board crop ROI for T2 CV |

### Live Controls & Operator Judgment Syntax

#### During an episode
- **`Enter` / `Space` (or `Ctrl+C`)**: stop immediately upon task completion so `T_actual`, `E_time`, and `EPH` record true completion speed instead of waiting for `H_max`.
- **`x` or `Esc`**: immediate safety e-stop (defaults the judgment tag to Level-2 safety violation `x`).

#### After an episode
Enter the stage tag plus optional space-separated modifiers:

| Token | Meaning | Example |
|---|---|---|
| `s0`–`s4` | Highest milestone reached (see per-task rubric below) | `s4`, `s2` |
| `v=N` | Level-1 task violation count (wrong object, knocked distractor, etc.) | `s4 v=1` |
| `k=DONE/TOTAL` | Completed items on multi-object tasks (`T3`, `T4`, `T5` only) | `s3 k=2/3` |
| `r=N` | **In-episode grasp retries** (overrides auto-detected gripper cycle count; does **not** repeat the card) | `s4 r=1` |
| `c=0.XX` | Manual T2 ink clearance override (`0.0`–`1.0` or `0`–`100`) | `s2 c=0.62` |
| `x` | Level-2 safety accident (`SR=0`, `Score=0`) | `x` |
| `redo` | Invalidate current trial (e.g. operator mis-placed prop) and re-run the same card immediately | `redo` |

> **Note**: `r=N` records how many grasp retries the robot performed *within the episode that just finished*. To run a card multiple times, pass `--benchmark-repeats K` when starting evaluation; to discard and re-run the current episode, type `redo`.

#### Per-task `S0`–`S4` stage definitions (`S0 = 0` for all tasks: no meaningful progress)

| Task | `S1` (10) | `S2` (25) | `S3` (45) | `S4` (70–100) |
|---|---|---|---|---|
| `T1` | End-effector enters target grasp zone | Lifts target bowl/object `>= 3 cm` stably | Transports over white plate | Releases stably inside plate for `>= 2 s` |
| `T2` | Torso lift aligns within `+/- 5 cm` of ink | Eraser stably contacts board | Wipes board with CV clearance `< 85%` | CV ink clearance `>= 85%` |
| `T3` | End-effector approaches first piece | Stably grasps and lifts piece | `>= 1` piece flush in slot (`k/K`) | All remaining pieces flush, zero dislodged |
| `T4` | Base navigates within `35 cm` of object | Arm reaches and grasps floor object | Transports over bin (`k/K`) | All target objects placed into bin |
| `T5` | Arm(s) approach valid target block | Stably grasps target block | `>= 50%` blocks sorted correctly (`k/K`) | All blocks sorted per instruction, zero errors |
| `T6` | Torso lift aligns to target peg height | Grasps mug handle and lifts mug | Aligns handle onto target peg | Releases and mug hangs stably `>= 2 s` |

### Auto-Reset Behavior

- `--auto-reset` is enabled by default. On startup, the runner calls `alohamini.fixed.capture()` on `arm_left`, `arm_right`, and `lift_axis` (base velocities are excluded).
- Before episode 2 and onward (and right after each `T2` episode before live whiteboard capture), `_reset_robot_to_initial()` calls `alohamini.fixed.restore(..., timeout_s=60.0)` with conservative bounded joint ramps, followed by `stop_owned_robot()` measured hold cleanup.
- Pass `--no-auto-reset` to skip both startup capture and inter-episode motion.
- Note: startup capture records the robot's pose when `alohamini evaluate` connects; place the robot in the task's starting pose before launching episode 1.

## Non-Interactive Mode & Offline Scoring

When `--benchmark-non-interactive` is set:

1. If an external `judge_fn` is provided (Python API / simulation harness), its verdict is scored directly.
2. Safety e-stops are scored as Level-2 safety violations (`SR=0, Score=0`).
3. On `T2`, if live post-retract CV measures `clearance >= 0.85` **and** active joint motion is non-zero (`L_actual > 1e-3`), the episode is objectively scored as `S4`.
4. **All other trials** (including `T1`/`T3`–`T6` without an objective verifier, and `T2` with `clearance < 0.85` or zero motion) are **never** assigned fabricated `S4` or `S2` scores. Instead, their real trajectories, wall-clock duration, path length, gripper retries, and `clearance_ratio` are saved to `<output_dir>/pending_annotations.jsonl` with `"stage": null, "status": "pending_judgment"`.

To score pending episodes after human review (or score any EmbodiChain simulation dataset):

1. Fill in `"stage": "S0"`–`"S4"` (and optional `task_violations` / `completed_items`) in `pending_annotations.jsonl` (or a new JSONL file).
2. Run `score-dataset`:

```bash
alohamini benchmark score-dataset ~/Alohamini_workspace/datasets/<dataset_name> \
  --annotations ~/Alohamini_workspace/logs/bench_out/pending_annotations.jsonl \
  --output ~/Alohamini_workspace/logs/bench_out \
  --source real
```

- Rows with unset `"stage": null` are rejected explicitly instead of defaulting to `S4`.
- Explicit JSON `null` values in optional fields (`t_actual_s`, `l_actual`, `l_demo`, `retries`, etc.) safely fall back to Parquet trajectory metrics and built-in references.
- Existing scored records in `<output_dir>/results.jsonl` (such as auto-verified `T2` runs) are preserved and merged via upsert.

## Scoring & Metrics Specification

- **Clean success (`S4`, `v = 0`)**:
  - `SR = 1`, `Prog% = 100%`
  - `E_time = clip((H_max - T_actual) / (H_max - T_demo), 0, 1)`
  - `E_path = min(1, L_demo / L_actual)` (computed over normalized active joints; omitted only if `L_demo` or `L_actual` is unavailable)
  - `Score = 70 + 20 * E_time + 10 * E_path ∈ [70, 100]`
- **Clean failure (`S0`–`S3`, `v = 0`)**:
  - `SR = 0`, `Score = Prog% = P_fail ∈ [0, 55]`
  - Single-item base points: `S0 = 0`, `S1 = 10`, `S2 = 25`, `S3 = 45`
  - Multi-item (`T3`/`T4`/`T5`, `S2+` with `completed_items = k`): `min(55, 25 + 30 * k / K)`
  - Whiteboard (`T2`, `S2+` with CV `clearance_ratio = r`): `max(25, min(55, 60 * r))`
- **Level-1 task violation (`v >= 1`, `safety = 0`)**:
  - `SR = 0`, `Score = min(35, max(0, P_fail - 10 * v))` (strictly dominated by clean `S3` and clean `S4`)
- **Level-2 safety violation (`x`)**:
  - `SR = 0`, `Score = 0`, `Prog% = 0%`
- **Throughput & statistics**:
  - `EPH = 3600 * N_success / sum(T_actual)` (effective completions per hour)
  - Single-round (`K = 1`): 95% Wilson confidence intervals on `SR%`
  - Multi-round (`K >= 2`): per-round and per-card `Mean ± SD`

## T2 Whiteboard Vision Verification

Live `T2` runs capture an unobstructed pre-episode frame before motion starts and a post-episode frame after arm retraction (preferring `forward` / `cam_high` / `head`), then evaluate CIE Lab + adaptive-threshold ink removal (`r >= 0.85` passes `S4`) and save a side-by-side debug PNG under `<output_dir>/whiteboard_debug/`.

Standalone verification CLI:

```bash
# From before/after image files
alohamini benchmark clearance --before start.png --after end.png --debug diff.png

# From a saved episode directory
alohamini benchmark clearance --episode-dir ~/Alohamini_workspace/datasets/t2_eval/episodes/episode_000000 --debug diff.png
```

## Backfill, Reporting & Output Artifacts

### Backfill or edit one card manually

```bash
alohamini benchmark add-result ~/Alohamini_workspace/logs/bench_out \
  --model-name ACT --card T1-L0-01 --round 1 --stage S4 \
  --time 12.4 --path-length 3.6 --retries 0
```

### Combine multiple models into Markdown & Excel

```bash
alohamini benchmark report \
  ~/Alohamini_workspace/logs/bench_ACT/results.jsonl \
  ~/Alohamini_workspace/logs/bench_SmolVLA/results.jsonl \
  --output ~/Alohamini_workspace/logs/leaderboard.md \
  --xlsx-output ~/Alohamini_workspace/logs/leaderboard.xlsx \
  --json-output ~/Alohamini_workspace/logs/leaderboard.json
```

### Files written to `--benchmark-output`

| File / Directory | Contents |
|---|---|
| `results.jsonl` | Source-of-truth scored trials (one JSON record per `(model_name, round_index, card_id)`) |
| `pending_annotations.jsonl` | Unverified non-interactive trials awaiting human stage review (`stage: null`) |
| `summary.csv` | Flat per-trial table for spreadsheet/script analysis |
| `summary.md` | Paper-ready Markdown leaderboard (SR%, Score, Prog%, EPH, CI / Mean ± SD) |
| `summary.xlsx` | Zero-dependency 3-sheet Excel workbook (Main Leaderboard, Episode Details, Task/Slice Breakdown) |
| `whiteboard_debug/` | Side-by-side before/after ink mask visualizations for `T2` |

The recorded evaluation dataset is also saved under `~/Alohamini_workspace/datasets/<dataset_name>/` in LeRobot v3 format, with card-to-episode provenance written to `meta/benchmark2pro.json`.
