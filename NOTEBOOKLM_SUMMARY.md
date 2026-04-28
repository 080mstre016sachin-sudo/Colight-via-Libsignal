# Signal Optimization via CoLight - NotebookLM Update Package

## Project Snapshot (April 27, 2026)

This document is the current upload-ready summary for NotebookLM and reflects recent stabilization work in the Streamlit CoLight training pipeline.

## 1. Current System Scope

### Core Components
- End-to-end traffic signal optimization pipeline for SUMO to CityFlow to CoLight training.
- Main training interface in `ColightviaLibsignal/app.py` (Streamlit).
- Reinforcement learning backend in `ColightviaLibsignal/libsignal/`.
- CityFlow conversion and validation tooling in `scripts/` and `cityflow_output/`.

### Primary Training Data Path
- Training-ready input folder: `cityflow_output/restructured_jinan_style/training_ready`.
- Runtime files loaded by training tab:
  - `roadnet.json`
  - `flow.json`
  - `config.json`
- Current validated vehicle scale: 31,283 vehicles.

## 2. Major Recent Fixes (Applied)

### A. CoLight GAT Runtime Shape Errors Resolved
Issue chain observed during training startup:
- Matrix multiplication shape mismatch in GAT layer.
- Reshape errors for hidden representation with multi-head attention.

Root causes fixed in `ColightviaLibsignal/libsignal/agent.py`:
- Corrected attention aggregation semantics to per-head neighbor aggregation.
- Preserved requested hidden width across head projection adjustments.
- Added safe padding/truncation guard if incoming feature dimension drifts.
- Added adjacency normalization fallback for malformed adjacency input.
- Added safe behavior for empty observation cases.

Result:
- CoLight forward pass remains dimension-consistent for 5-head, 64-hidden setup.
- Training no longer crashes on early-episode tensor shape mismatches.

### B. Metrics Consistency Fix
Issue:
- Average travel time could remain stale or incorrect due to wrong accumulator usage.

Fix in `ColightviaLibsignal/libsignal/metrics.py`:
- `average_travel_time` now uses accumulated world `total_travel_time` correctly.
- Backward-compatible sync of total travel time fields maintained.

Result:
- Travel-time metrics in training dashboard now reflect runtime progression.

### C. Streamlit Training Loop Hardening
Fixes in `ColightviaLibsignal/app.py`:
- Agent rebuild now occurs when shape-critical config changes:
  - hidden_dim
  - num_heads
  - device
  - intersection count
- Mid-run protection if observation intersection count changes.
- Selected action is now passed into `world.step(action)`.
- Episode loop exits cleanly when environment reports `done`.

Result:
- Reduced cascading runtime errors across repeated training attempts.

## 3. New Persistent Training Logs (Upload-Relevant)

### New Run Log Folder
- Base folder created under project:
  - `ColightviaLibsignal/training_runs/`
- Each training launch creates:
  - `ColightviaLibsignal/training_runs/run_YYYYMMDD_HHMMSS/`

### Per-Run Log Artifacts
Each run writes:
- `training.log` (human-readable timeline)
- `step_metrics.csv` (step-wise metrics)
- `episode_summaries.jsonl` (one JSON summary per episode)
- `training_config.json` (runtime config snapshot)
- `error_traceback.txt` (only if a training exception occurs)

### Why This Matters for NotebookLM
- Enables uploading real training evidence, not just static code/docs.
- Preserves experiment traceability for debugging and reporting.
- Supports future comparison across runs.

## 4. Verified Runtime Status

### Environment
- OS: Windows
- GPU detected: NVIDIA GeForce RTX 4050 Laptop GPU
- Python environment active via project venv

### Training Behavior
- Pre-flight checks pass for:
  - Jinan-style format validation
  - Simulation window synchronization
  - Roadnet topology and signal logic
  - Hyperparameter/hardware safety
  - Path validation
- Training proceeds beyond startup with step updates and non-zero progression.

## 5. Recommended NotebookLM Upload Set

For highest value context in NotebookLM, upload at least:
- `NOTEBOOKLM_SUMMARY.md` (this file)
- `README.md`
- `CityFlow_Simulator_Complete_Work_Updated.md`
- `ColightviaLibsignal/README.md`
- Latest run files from `ColightviaLibsignal/training_runs/run_*/`:
  - `training.log`
  - `step_metrics.csv`
  - `episode_summaries.jsonl`
  - `training_config.json`
  - `error_traceback.txt` (if present)

## 6. NotebookLM Target

- Existing notebook ID used by uploader scripts:
  - `78b76dff-0baa-458b-8d68-0fc5cdf62b83`

This summary is updated to include all current stabilization and logging changes prior to NotebookLM upload.
