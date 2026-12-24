# AlohaMini-Bench (`benchmark2pro`)

**English** | [简体中文](zh-CN/benchmark.md)

Activate the `alohamini` environment. The benchmark is algorithm-agnostic and accepts any native AlohaMini checkpoint (`--policy.path`) or external Python policy (`--policy module:factory`). Live evaluation requires a calibrated robot Host (`<PI_IP>`); offline scoring, whiteboard verification, and report merging run without robot hardware.

| Objective | Command | Output |
|---|---|---|
| Interactive guided run (recommended) | `alohamini evaluate --host <PI_IP> --robot_model alohamini2pro --benchmark2pro` | Step-by-step setup + dataset + summaries |
| Inspect task cards | `alohamini benchmark list` | Card IDs, tiers, perturbation axes, time limits, setup |
| Inspect built-in references | `alohamini benchmark refs` | Built-in `T_demo`, `L_demo`, and 18-DoF initial poses |
| Export cards to YAML / JSON | `alohamini benchmark export-suite --output cards.yaml` | Standalone suite file |
| Measure T2 whiteboard clearance | `alohamini benchmark clearance --before a.png --after b.png` | Ink clearance ratio `r` and optional debug PNG |
| Score a saved real or sim dataset | `alohamini benchmark score-dataset DATASET --annotations ANN.jsonl --output OUT` | Merged `results.jsonl` + refreshed summaries |
| Backfill or update one card | `alohamini benchmark add-result OUT --model-name M --card ID --stage S4 ...` | Upserted record + refreshed summaries |
| Combine multiple models | `alohamini benchmark report A/results.jsonl B/results.jsonl --xlsx-output all.xlsx` | Combined Markdown, JSON, and 3-sheet Excel |

## Benchmark Suite (`benchmark2pro-v1`)

`benchmark2pro-v1` defines 6 tasks with **36 universal cards** (`L0=3` ID, `L1=2` mild OOD, `L2=1` strong OOD per task) plus **4 language-conditioned semantic (`S`) cards** (`T1-S-01`, `T1-S-02`, `T5-S-01`, `T5-S-02`). Built-in `T_demo`, active-joint `L_demo`, and 18-DoF initial poses load automatically from `src/alohamini/benchmark/assets/demo_refs_v1.json`.

| Task | Name | Capability | Active Groups (DoF) | `T_demo` | `H_max` | `L_demo` | Init Lift | Cards |
|---|---|---|---|---:|---:|---:|---:|---|
| `T1` | Tabletop Pick-and-Place | Basic generalization | `arm_left`, `arm_right` (7) | 5.6 s | 45 s | 3.1473 | `569.8 mm` | 6 + 2 `S` |
| `T2` | Whiteboard Wiping | Active perception | `arm_left`, `arm_right`, `lift_axis` (8) | 29.0 s | 60 s | 8.2993 | `0.0 mm` | 6 |
| `T3` | Tangram Insertion | Fine manipulation | `arm_left`, `arm_right` (7) | 48.4 s | 90 s | 16.5359 | `592.6 mm` | 6 |
| `T4` | Mobile Floor Retrieval | Mobility & environment | `arm_left`, `arm_right`, `base` (16) | 46.9 s | 90 s | 11.8122 | `0.0 mm` | 6 |
| `T5` | Bimanual Block Sorting | Task understanding | `arm_left`, `arm_right` (14) | 17.8 s | 90 s | 16.2136 | `599.6 mm` | 6 + 2 `S` |
| `T6` | Mug Rack Hanging | Spatial perception | `arm_left`, `arm_right`, `lift_axis` (8) | 20.5 s | 60 s | 4.9210 | `299.8 mm` | 6 |

You do not need to finish all 36+4 cards in one session: evaluate one task, tier, or subset of cards at a time, press `q` to save and exit anytime, and reuse the same output directory to merge or resume automatically.

## Interactive Live Evaluation (Recommended)

Start with a minimal command—no long flags or hand-written `run.json` required:

```bash
alohamini evaluate --host <PI_IP> --robot_model alohamini2pro --benchmark2pro
```

Before loading weights or connecting to the robot, the startup wizard prompts only for options not passed on the CLI:

1. **Task scope**: pick one or more of `T1`–`T6`, `d` (desktop 3 tasks), or `a` (all 6 tasks).
2. **Policy / checkpoint**: scans `~/Alohamini_workspace/runs/` for native checkpoints and `~/Alohamini_workspace/logs/` for saved manifests; pick by index, paste a path or `module:factory`, or enter `m` when multiple tasks are selected to assign one checkpoint per task (auto-saves `<output_dir>/run_manifest.json` for reuse).
3. **Policy name**: report grouping label and default output folder name (inferred from checkpoint path; press Enter to accept).
4. **Difficulty tiers**: choose `all`, `std` (universal `L0`/`L1`/`L2` only, skipping `S` for non-language policies), or any subset (`L0`, `L0 L1`, etc.).
5. **Repeats `K`**: Enter defaults to `1` for screening; enter `2` or `3` for formal `Mean ± SD` runs.
6. **Output directory & resume**: defaults to `~/Alohamini_workspace/logs/bench_<model_name>`. If overlapping records for the same model already exist, the wizard offers to skip completed cards before showing the execution plan for confirmation.

**Execution and field judgment:**

- **18-DoF reset & timing**: `--auto-reset` (default on; disable with `--no-auto-reset`) smoothly resets all 18 DoFs (`arm_left`, `arm_right`, `lift_axis`, and `x.vel/y.vel/theta.vel = 0.0`) to the task's built-in initial pose (or `--benchmark-init-pose`) **before** every episode starts inference. Static `--fixed-dimensions` override matching reset axes; `--fixed-current` binds after reset completes. Episode timing `T_actual` measures only the policy control loop.
- **Hotkeys & judgment**: press `Enter` / `Space` (or `Ctrl+C`) upon completion for exact timing, or `x` / `Esc` for safety e-stop. After each episode, the step-by-step prompt displays the task's `0`–`4` milestones and asks one field per Enter: stage (`0`–`4`, `x` safety stop, or `redo` to re-run), completed items (multi-object `T3`/`T4`/`T5` at `S2`/`S3`), task violations (`Enter` = `0`), and in-episode grasp retries (`Enter` = auto-detected count).

| Task | `S1` (10) | `S2` (25) | `S3` (50) | `S4` (70–100) |
|---|---|---|---|---|
| `T1` | Enters target grasp zone | Lifts target `>= 3 cm` stably | Transports over white plate | Releases inside plate `>= 2 s` |
| `T2` | Lift aligns within `+/- 5 cm` of ink | Eraser stably contacts board | Wipes board, CV clearance `< 85%` | CV ink clearance `>= 85%` |
| `T3` | Approaches first piece | Grasps and lifts piece | `>= 1` piece flush in slot (`k/K`) | All pieces flush, zero dislodged |
| `T4` | Base navigates within `35 cm` | Reaches and grasps floor object | Transports over bin (`k/K`) | All target objects placed in bin |
| `T5` | Arm(s) approach target block | Grasps target block | `>= 50%` sorted correctly (`k/K`) | All blocks sorted per instruction |
| `T6` | Lift aligns to target peg | Grasps mug handle and lifts | Aligns handle onto target peg | Releases, mug hangs `>= 2 s` |

`S0` (`0` points) means no meaningful progress.

## Direct CLI and Multi-Checkpoint Switching

Pass flags explicitly for repeatable or scripted runs (any omitted option still falls back to the startup wizard in interactive mode):

```bash
# Shared multi-task checkpoint (or --policy module:factory for external policies)
alohamini evaluate --host <PI_IP> --robot_model alohamini2pro \
  --policy.path ~/Alohamini_workspace/runs/my_policy/checkpoint \
  --device cuda --fps 30 --benchmark2pro \
  --model-name MyPolicy --benchmark-tasks T1 T2 T3 --benchmark-tiers L0 L1 L2 \
  --benchmark-repeats 1 --benchmark-output ~/Alohamini_workspace/logs/bench_MyPolicy
```

- **Filtering flags**: `--benchmark-tasks`, `--benchmark-tiers`, `--benchmark-cards`, `--benchmark-desktop-only`, `--benchmark-no-semantic` (skip `S` cards for non-language policies), `--benchmark-order card|round`, and `--benchmark-resume`.
- **Per-task checkpoints**: choose any of three workflows—(1) use `m` mode in the interactive wizard to assign per-task checkpoints and auto-save `run_manifest.json`; (2) run each task separately with the same `--benchmark-output` and `--model-name` (auto-merged by `(model_name, round_index, card_id)`); or (3) pass `--benchmark-manifest run_manifest.json` directly (edit the JSON when per-task `fixed_dimensions`, `fixed_current`, or `initial_pose` overrides are needed):

```json
{
  "model_name": "MyPolicy",
  "defaults": { "device": "cuda", "n_action_steps": 1 },
  "tasks": {
    "T1": {
      "checkpoint": "~/Alohamini_workspace/runs/pickup_policy/checkpoint",
      "fixed_dimensions": ["lift_axis"],
      "fixed_current": ["arm_right", "base"]
    },
    "T6": {
      "checkpoint": "~/Alohamini_workspace/runs/mugrack_policy/checkpoint",
      "fixed_current": ["arm_right", "base"]
    }
  }
}
```

```bash
alohamini evaluate --host <PI_IP> --robot_model alohamini2pro \
  --benchmark2pro --benchmark-manifest ~/Alohamini_workspace/logs/bench_MyPolicy/run_manifest.json \
  --benchmark-no-semantic --benchmark-output ~/Alohamini_workspace/logs/bench_MyPolicy
```

## Non-Interactive Mode and Offline Scoring

`--benchmark-non-interactive` requires an explicit `--policy`, `--policy.path`, or `--benchmark-manifest`. Safety stops score `0`, `T2` episodes with live post-retract CV clearance `>= 85%` and non-zero motion score `S4`, and all other unverified trials are written to `<output_dir>/pending_annotations.jsonl` (`"stage": null`) with real trajectory and timing metrics.

After filling `"stage": "S0"`–`"S4"` (or scoring any saved real/EmbodiChain dataset), run:

```bash
alohamini benchmark score-dataset ~/Alohamini_workspace/datasets/<dataset_name> \
  --annotations ~/Alohamini_workspace/logs/bench_out/pending_annotations.jsonl \
  --output ~/Alohamini_workspace/logs/bench_out --source real
```

Existing records in `<output_dir>/results.jsonl` are preserved and merged via upsert.

## Scoring Rules

- **Clean success (`S4`, `v = 0`)**: `SR = 1`, `Score = 70 + 20 * E_time + 10 * E_path ∈ [70, 100]`, where `E_time = clip((H_max - T_actual) / (H_max - T_demo), 0, 1)` and `E_path = min(1, L_demo / L_actual)`.
- **Clean failure (`S0`–`S3`, `v = 0`)**: `SR = 0`, `Score = Prog% = P_fail ∈ [0, 55]` (`S0=0, S1=10, S2=25, S3=50`; multi-object `S2+`: `min(55, 25 + 30 * k / K)`; `T2` CV `S2+`: `max(25, min(55, 60 * r))`).
- **Level-1 task violation (`v >= 1`)**: `SR = 0`, `Score = min(35, max(0, P_fail - 20 * v))` (`S4` base `P_fail = 55`).
- **Level-2 safety violation (`x`)**: `SR = 0`, `Score = 0`, `Prog% = 0%`.
- **Aggregates**: `EPH = 3600 * N_success / sum(T_actual)`; `K = 1` reports 95% Wilson CI on total `SR%`, and `K >= 2` reports `Mean ± SD`.

## Whiteboard CV, Backfill, and Reports

Live `T2` episodes capture unobstructed frames before motion and after arm retraction (skipped on safety e-stop; camera priority `forward`, `head`, `front`, `top`, `cam_high`, `overhead`, override via `--whiteboard-camera` / `--whiteboard-roi`) and save debug overlays to `whiteboard_debug/`.

```bash
alohamini benchmark clearance --before start.png --after end.png --debug diff.png

alohamini benchmark add-result ~/Alohamini_workspace/logs/bench_out \
  --model-name MyPolicy --card T1-L0-01 --round 1 --stage S4 --time 12.4

alohamini benchmark report run_a/results.jsonl run_b/results.jsonl \
  --output leaderboard.md --xlsx-output leaderboard.xlsx --json-output leaderboard.json
```

Outputs under `--benchmark-output`: `results.jsonl`, `pending_annotations.jsonl` (if any), `run_manifest.json` (auto-saved by interactive per-task mode), `summary.csv`, `summary.md`, `summary.xlsx` (sheets: `题卡`, `实验记录`, `结果汇总`), and `whiteboard_debug/`. Recorded episodes are saved under `~/Alohamini_workspace/datasets/<dataset_name>/` in LeRobot v3 format with card mapping in `meta/benchmark2pro.json`.
