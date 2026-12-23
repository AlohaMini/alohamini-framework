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

| Task | Name | Capability | Active Groups (DoF) | `T_demo` | `H_max` | Built-in `L_demo` | Init Lift | Cards |
|---|---|---|---|---:|---:|---:|---:|---|
| `T1` | Tabletop Pick-and-Place | Basic generalization | `arm_left`, `arm_right` (7) | 5.6 s | 45 s | 3.1473 | `569.8 mm` | 6 + 2 `S` |
| `T2` | Whiteboard Wiping | Active perception | `arm_left`, `arm_right`, `lift_axis` (8) | 29.0 s | 60 s | 8.2993 | `0.0 mm` | 6 |
| `T3` | Tangram Insertion | Fine manipulation | `arm_left`, `arm_right` (7) | 48.4 s | 90 s | 16.5359 | `592.6 mm` | 6 |
| `T4` | Mobile Floor Retrieval | Mobility & environment | `arm_left`, `arm_right`, `base` (16) | 46.9 s | 90 s | 11.8122 | `0.0 mm` | 6 |
| `T5` | Bimanual Block Sorting | Task understanding | `arm_left`, `arm_right` (14) | 17.8 s | 90 s | 16.2136 | `599.6 mm` | 6 + 2 `S` |
| `T6` | Mug Rack Hanging | Spatial perception | `arm_left`, `arm_right`, `lift_axis` (8) | 20.5 s | 60 s | 4.9210 | `299.8 mm` | 6 |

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

- **Multi-task checkpoint (SmolVLA / π0.5 / OpenWAM)**: loaded once per run. Each card automatically updates `policy.task` to the card prompt, switches the pre-episode reset pose to the active task's built-in dataset `initial_pose`, and pauses cleanly when switching physical workcells (`T1 -> T3`).
- **Single-task checkpoints (e.g. one ACT checkpoint per task)**: two options:
  1. **Single-command manifest (`--benchmark-manifest run.json`)**: declare per-task `checkpoint`, `fixed_dimensions`, `fixed_current`, `n_action_steps`, or custom `initial_pose` in one JSON file. When moving from `T1` to `T3`, the runner closes the previous policy, frees GPU VRAM, loads the next task's checkpoint, verifies calibration, and resets to the new task's dataset initial pose automatically:
     ```json
     {
       "model_name": "ACT",
       "defaults": { "device": "cuda", "n_action_steps": 1, "temporal_ensemble_coeff": 0.01 },
       "tasks": {
         "T1": {
           "checkpoint": "~/Alohamini_workspace/runs/act_pickup/checkpoint",
           "fixed_dimensions": ["lift_axis"],
           "fixed_current": ["arm_right", "base"]
         },
         "T6": {
           "checkpoint": "~/Alohamini_workspace/runs/act_mugrack/checkpoint",
           "fixed_current": ["arm_right", "base"]
         }
       }
     }
     ```
     ```bash
     alohamini evaluate --host 192.168.2.2 --robot_model alohamini2pro \
       --benchmark2pro --benchmark-manifest run.json \
       --benchmark-no-semantic \
       --benchmark-output ~/Alohamini_workspace/logs/bench_ACT
     ```
  2. **Per-task commands**: run one task at a time pointing to the **same `--benchmark-output` and `--model-name`**; existing scored rows are merged via upsert rather than overwritten.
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
| `--benchmark-repeats K` | prompted (`1` in non-interactive) | Repeats per card (`K >= 2` enables `Mean ± SD`); interactive startup asks if omitted |
| `--benchmark-order` | `card` | `card` (finish `K` repeats per card) or `round` (interleaved sweeps) |
| `--auto-reset` / `--no-auto-reset` | `--auto-reset` | Before **every** episode (starting from episode 1), smoothly restore arms + lift via `alohamini.fixed.restore()` to the task's dataset `initial_pose` strictly before inference starts |
| `--benchmark-init-pose FILE/JSON` | built-in dataset pose | Override built-in frame-0 dataset `initial_pose` (per-task or flat joint dict) |
| `--benchmark-manifest FILE` | none | Per-task checkpoint/options JSON manifest for automatic single-task model switching |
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

#### After an episode (step-by-step fill-in wizard)
After each episode finishes, the runner prints the current task's exact `0`–`4` stage descriptions and walks through one field per Enter (all optional fields have defaults):

1. **Stage (`①`)**: enter `0`, `1`, `2`, `3`, `4` (or `s0`–`s4`), `x` (Level-2 safety stop, finishes immediately), or `redo` (discard and re-run this episode immediately). On `T2` with passing CV clearance (`>= 85%`), pressing Enter accepts `4`.
2. **Completed items (multi-object `T3`/`T4`/`T5` when stage is `2` or `3` only)**: enter count `0..K` or press Enter to skip.
3. **Task violations**: enter Level-1 violation count (wrong object, knocked distractor) or press Enter for `0`.
4. **In-episode grasp retries (skipped on `S0` and `T2`)**: press Enter to accept the auto-detected gripper retry count (or type a corrected integer). This is **not** the repeat count—use `--benchmark-repeats K` or the startup repeat prompt to run multiple rounds.

Single-line shortcuts (`s4 v=1`, `4 v=1`, `s3 k=2/3`) also remain supported at prompt `①`.

#### Per-task `S0`–`S4` stage definitions (`S0 = 0` for all tasks: no meaningful progress)

| Task | `S1` (10) | `S2` (25) | `S3` (50) | `S4` (70–100) |
|---|---|---|---|---|
| `T1` | End-effector enters target grasp zone | Lifts target bowl/object `>= 3 cm` stably | Transports over white plate | Releases stably inside plate for `>= 2 s` |
| `T2` | Torso lift aligns within `+/- 5 cm` of ink | Eraser stably contacts board | Wipes board with CV clearance `< 85%` | CV ink clearance `>= 85%` |
| `T3` | End-effector approaches first piece | Stably grasps and lifts piece | `>= 1` piece flush in slot (`k/K`) | All remaining pieces flush, zero dislodged |
| `T4` | Base navigates within `35 cm` of object | Arm reaches and grasps floor object | Transports over bin (`k/K`) | All target objects placed into bin |
| `T5` | Arm(s) approach valid target block | Stably grasps target block | `>= 50%` blocks sorted correctly (`k/K`) | All blocks sorted per instruction, zero errors |
| `T6` | Torso lift aligns to target peg height | Grasps mug handle and lifts mug | Aligns handle onto target peg | Releases and mug hangs stably `>= 2 s` |

### Auto-Reset & Strict Reset-Before-Inference Order

- `--auto-reset` is enabled by default. All 6 official tasks ship with pre-calibrated **18-DoF** frame-0 median `initial_pose` targets (`arm_left` 7 + `arm_right` 7 + `x.vel/y.vel/theta.vel = 0.0` + `lift_axis.height_mm` 1) inside `assets/demo_refs_v1.json`.
- **On every episode starting from Episode 1** (including repeats, `redo`, and task switches), after operator safety confirmation, `_reset_robot_to_initial()` runs `alohamini.fixed.restore(..., timeout_s=60.0)` + `stop_owned_robot()` **strictly before** binding `--fixed-current`, capturing `live_before`, calling `dataset.begin_episode()`, `policy.reset()`, and `select_action()`.
- Base velocities are held at `0.0` during reset so the wheels come to a complete stop before inference begins; on mobile tasks (`T4`) the base remains free to move during inference unless explicitly fixed.
- Explicit static `--fixed-dimensions` targets override the corresponding dimensions in the reset target, while `--fixed-current` dimensions are captured *after* the task's initial reset completes so `FixedGuard` never locks onto a stale startup or prior-task pose.
- If reset fails, non-interactive mode aborts instead of launching from an unverified pose, while interactive mode prompts to retry (`r`), continue after manual positioning, skip (`s`), or quit (`q`). On `T2`, post-episode auto-retract is skipped after a safety e-stop (`x` / `Esc`).
- Episode wall-clock timing (`T_actual`) is bracketed inside `run_evaluation()` (`on_episode_start` to `on_episode_end`), excluding both pre-episode reset and post-episode teardown from `T_actual`, `E_time`, and `EPH`.
- Pass `--benchmark-init-pose` to override built-in starting poses, or `--no-auto-reset` to disable automated resets.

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
  - Single-item base points: `S0 = 0`, `S1 = 10`, `S2 = 25`, `S3 = 50` (`S4` base before violation penalty = `55`)
  - Multi-item (`T3`/`T4`/`T5`, `S2+` with `completed_items = k`): `min(55, 25 + 30 * k / K)`
  - Whiteboard (`T2`, `S2+` with CV `clearance_ratio = r`): `max(25, min(55, 60 * r))`
- **Level-1 task violation (`v >= 1`, `safety = 0`)**:
  - `SR = 0`, `Score = min(35, max(0, P_fail - 20 * v))` (strictly dominated by clean `S3` and clean `S4`)
- **Level-2 safety violation (`x`)**:
  - `SR = 0`, `Score = 0`, `Prog% = 0%`
- **Throughput & statistics**:
  - `EPH = 3600 * N_success / sum(T_actual)` (effective completions per hour)
  - Single-round (`K = 1`): 95% Wilson confidence intervals on `SR%`
  - Multi-round (`K >= 2`): per-round and per-card `Mean ± SD`

## T2 Whiteboard Vision Verification

Live `T2` runs capture an unobstructed pre-episode frame before motion starts and a post-episode frame after arm retraction (preferring `forward` / `head` / `front` / `top` / `cam_high` / `overhead`), then evaluate CIE Lab + adaptive-threshold ink removal (`r >= 0.85` passes `S4`) and save a side-by-side debug PNG under `<output_dir>/whiteboard_debug/`.

Standalone verification CLI:

```bash
# From before/after image files (works with any dataset or live capture)
alohamini benchmark clearance --before start.png --after end.png --debug diff.png

# From a legacy alohamini-episodes directory (for LeRobot v3 datasets, use `score-dataset`)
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
| `summary.xlsx` | Zero-dependency 3-sheet Excel workbook (`题卡`, `实验记录`, `结果汇总`) |
| `whiteboard_debug/` | Side-by-side before/after ink mask visualizations for `T2` |

The recorded evaluation dataset is also saved under `~/Alohamini_workspace/datasets/<dataset_name>/` in LeRobot v3 format, with card-to-episode provenance written to `meta/benchmark2pro.json`.
