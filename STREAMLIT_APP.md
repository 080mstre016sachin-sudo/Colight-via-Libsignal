# Streamlit App Complete Guide

## Overview

The Streamlit app (`ColightviaLibsignal/app.py`) is the main user interface for the Signal Optimization via CoLight project. It provides 5 tabs for data conversion, training, validation, and real-time optimization.

---

## Getting Started

### Installation & Launch

```bash
# Install dependencies
cd ColightviaLibsignal
pip install -r requirements.txt

# Launch app
streamlit run app.py

# Access at: http://localhost:8501
```

### First Run

1. Upload roadnet and flow files (or use defaults)
2. Configure training parameters
3. Start training
4. Monitor progress in real-time
5. Download results

---

## Tab 1: Data Conversion

**Purpose:** Convert SUMO (traffic simulation) files to CityFlow format

### Workflow

1. **Upload Files**
   - `Network.net.xml` - Road network topology
   - `*.rou.xml` - Vehicle routes and flow
   - `traffic_lights.add.xml` - Signal configuration

2. **Validation**
   - Check file format and integrity
   - Verify intersections and roads
   - Validate vehicle types

3. **Conversion**
   - Parse SUMO XML to CityFlow JSON
   - Map vehicle types (car/bus/truck)
   - Create roadnet.json and flow.json
   - Generate traffic_lights configuration

4. **Output**
   - `roadnet.json` - Network topology
   - `flow.json` - Vehicle routes
   - `config.json` - Simulation parameters
   - Conversion report

### Key Transformations

| SUMO Element | CityFlow Equivalent |
|-------------|-------------------|
| `<net>` | roadnet.json intersections + edges |
| `<route>` | flow.json vehicle routes |
| `<tlLogic>` | traffic_lights.add.xml phases |
| `<vType>` | vehicle_types.add.xml |

---

## Tab 2: Post-Processing

**Purpose:** Analyze prior training runs

### Features

1. **Run Selection**
   - Browse `training_runs/` directory
   - Filter by date/time
   - Load metrics from run

2. **Metrics Display**
   - Average travel time
   - Queue length trends
   - Vehicle throughput
   - Reward trajectory

3. **Chart Generation**
   - Travel time histogram (baseline vs optimized)
   - Queue length time series
   - Throughput by vehicle type
   - Phase distribution

4. **GEH Statistics**
   - Generalized Extreme Value Hypothesis
   - Goodness-of-fit measure
   - Threshold: GEH < 5 (acceptable)

5. **Export**
   - Thesis PDF generation
   - Charts as PNG images
   - Metrics as CSV

---

## Tab 3: CoLight Training (Primary)

**Purpose:** Train the GAT agent for adaptive signal control

### Configuration Sidebar

#### Device Selection
```
○ GPU (NVIDIA CUDA)
○ CPU
```
- Auto-detects GPU availability
- Shows device name if CUDA available

#### Training Parameters

| Parameter | Range | Default | Purpose |
|-----------|-------|---------|---------|
| **Number of Episodes** | 1-2000 | 10 | Training duration |
| **Steps per Episode** | 100-10000 | 7200 | Simulation length (1 step = 1s) |
| **Learning Rate** | 0.0001-0.01 | 0.001 | Gradient descent magnitude |
| **Gamma** | 0.9-0.999 | 0.95 | Reward discount factor |
| **Epsilon Start** | 0.5-1.0 | 0.9 | Initial exploration rate |
| **Epsilon End** | 0.01-0.3 | 0.05 | Final exploration rate |
| **Epsilon Decay** | 0.9-0.999 | 0.995 | Exploration schedule |

#### GAT Architecture

| Parameter | Range | Default | Purpose |
|-----------|-------|---------|---------|
| **GAT Heads** | 1-16 | 8 | Attention heads per layer |
| **Hidden Dimension** | 32-256 | 64 | Feature dimension size |

#### Simulation Duration

| Parameter | Range | Default | Purpose |
|-----------|-------|---------|---------|
| **Start Time** | 0-36000s | 28800s (8:00 AM) | Warm-up period |
| **End Time** | 1000-36000s | 36000s (10:00 AM) | Study period end |

### Data Management Sidebar

#### Dataset Upload
- Upload roadnet.json + flow.json
- Upload traffic_lights.add.xml
- Select active dataset for training
- View current dataset info

#### Baseline Upload
- Upload baseline metrics CSV/XLSX
- Baseline ID specification
- For comparison plots

### Training Controls

1. **Start Training Button**
   - Validates configuration
   - Creates timestamped run folder
   - Initializes agent
   - Begins training loop

2. **Real-Time Display**
   - Current episode / total episodes
   - Steps completed / total steps
   - Real-time metrics (queue, travel time, reward)
   - Progress bars

3. **Stop Training** (Optional)
   - Cleanly interrupt training
   - Save checkpoint at current episode
   - Preserve logs and artifacts

### Output Artifacts

**Timestamped Folder:** `training_runs/run_YYYYMMDD_HHMMSS/`

**Files Generated:**

1. **Metrics**
   - `step_metrics_batch_1_50.csv` - First 50 episodes
   - `step_metrics_batch_51_100.csv` - Episodes 51-100
   - `episode_summaries.jsonl` - Final per-episode stats
   - `training_config.json` - Run configuration

2. **Models**
   - `colight_weights_ep_50.pth` - Checkpoint at 50 episodes
   - `colight_weights_ep_100.pth` - Checkpoint at 100 episodes
   - `final_weights.pth` - Final trained model

3. **Post-Training Analysis**
   - `replay_file.txt` - 7200-step deterministic inference
   - `gat_attention.json` - Attention snapshots (5-step intervals)
   - `inference_metrics.csv` - Replay statistics

4. **Charts**
   - `travel_time_histogram_baseline_vs_colight.png`
   - `queue_length_time_series.png`
   - `throughput_by_vehicle_class.png`

5. **Thesis**
   - `thesis_summary.pdf` - Analysis report with GEH stats

6. **Archive**
   - `run_artifacts.zip` - Complete run for download

---

## Tab 4: Validation & Testing

**Purpose:** Evaluate trained models

### Features

1. **Model Loading**
   - Select from latest checkpoints
   - Load custom model weights
   - View model architecture info

2. **Test Dataset Selection**
   - New scenario upload
   - Existing dataset reuse
   - Route validation

3. **Inference Mode**
   - Deterministic (best phase)
   - Stochastic (exploration)
   - Baseline comparison

4. **Metrics Comparison**
   - Agent performance vs baseline
   - Percentage improvement
   - Per-vehicle-type breakdown

5. **Export Results**
   - Metrics CSV
   - Charts
   - Comparison report

---

## Tab 5: Real-Time Optimization

**Purpose:** Predict signal phases from live traffic counts

### Workflow

1. **Vehicle Count Upload**
   ```json
   {
       "timestamp": "2024-04-28T12:30:45",
       "intersection_counts": [
           [5, 3, 7, 2],  // Intersection 0: 4 approaches
           [4, 6, 3, 1],  // Intersection 1
           // ... up to 8 intersections
       ]
   }
   ```

2. **Model Selection**
   - Automatically loads latest checkpoint
   - Or select specific model
   - Verify architecture compatibility

3. **Phase Prediction**
   - CoLight processes vehicle counts
   - Outputs optimal phase for each intersection
   - Captures attention weights

4. **Visualization**
   - Attention heatmap (which intersections attend to each other)
   - Phase recommendations with confidence
   - Queue predictions

5. **Export**
   - Phase control commands (JSON)
   - Attention analysis (CSV)
   - Visualization (PNG)

### Input Format

```json
{
    "vehicle_counts": {
        "101": {"N": 5, "S": 3, "E": 7, "W": 2},
        "102": {"N": 4, "S": 6, "E": 3, "W": 1},
        ...
    }
}
```

### Output Format

```json
{
    "predictions": {
        "101": {"phase": 0, "confidence": 0.92},
        "102": {"phase": 2, "confidence": 0.87},
        ...
    },
    "attention": {
        "101": [0.8, 0.3, 0.6, ...],  // Attention to other intersections
        "102": [0.4, 0.9, 0.2, ...],
        ...
    },
    "timestamp": "2024-04-28T12:30:45"
}
```

---

## Advanced Features

### CSV Batch Rotation

**Automatic Management:**
```
Episode 1-50:   step_metrics_batch_1_50.csv
Episode 51-100: step_metrics_batch_51_100.csv
Episode 101-150: step_metrics_batch_101_150.csv
```

**Benefits:**
- Memory efficiency (don't load full training in memory)
- Incremental analysis during training
- Checkpointing at batch boundaries

### Checkpoint Strategy

**Automatic Checkpoints:**
```
Episode 50:  colight_weights_ep_50.pth
Episode 100: colight_weights_ep_100.pth
Episode 150: colight_weights_ep_150.pth
Final:       final_weights.pth
```

**Use Cases:**
- Resume training from checkpoint
- Compare models at different stages
- Early stopping if performance plateaus

### GEH Computation

**Formula:**
$$\text{GEH} = \sqrt{\frac{2(\text{Baseline} - \text{Optimized})^2}{\text{Baseline} + \text{Optimized}}}$$

**Interpretation:**
- GEH < 5: Acceptable match
- GEH 5-10: Marginal
- GEH > 10: Significant difference

**Application:** Validate optimization against baseline

---

## Hyperparameter Tuning Guide

### Quick Start (10 Episodes)
```
episodes = 10
steps = 7200
lr = 0.001
gamma = 0.95
num_heads = 8
hidden_dim = 64
```

### Short Training (100 Episodes)
```
episodes = 100
steps = 7200
lr = 0.001
gamma = 0.95
num_heads = 8
hidden_dim = 64
```

### Production Training (500+ Episodes)
```
episodes = 500-2000
steps = 7200
lr = 0.001
gamma = 0.95-0.99
num_heads = 8-12
hidden_dim = 64-128
```

### Tips

1. **Convergence Issues**
   - Reduce learning rate to 0.0001
   - Increase gamma to 0.99
   - Use more GAT heads (12-16)

2. **Slow Training**
   - Use GPU (CUDA)
   - Reduce hidden_dim to 32
   - Reduce num_heads to 4

3. **Unstable Loss**
   - Lower learning rate
   - Increase epsilon_decay
   - Reduce gamma

---

## Performance Optimization

### Memory Usage
- Per episode: ~10-50MB (depends on steps_per_episode)
- GPU VRAM: ~2-4GB with default settings
- CPU RAM: ~1-2GB

### Training Speed
- CPU: ~10-20 min for 100 episodes
- GPU: ~2-5 min for 100 episodes
- Bottleneck: CityFlow simulator (CPU-bound)

### Scaling
- Max intersections: 8 (hard limit from GAT architecture)
- Max episodes: 2000 (UI limit, can train longer if needed)
- Max steps/episode: 10000 (memory constraint)

---

## Common Workflows

### Workflow 1: Quick Test
```
1. Use default dataset
2. Set episodes = 10, steps = 3600
3. Start training (2-5 min)
4. Review metrics
5. Download artifacts
```

### Workflow 2: Production Training
```
1. Upload custom dataset
2. Set episodes = 500, steps = 7200
3. Configure baseline for comparison
4. Start training (1-2 hours on GPU)
5. Monitor checkpoints
6. Review final analysis
7. Generate thesis PDF
```

### Workflow 3: Real-Time Deployment
```
1. Complete production training
2. Load final_weights.pth
3. Switch to Real-Time Optimization tab
4. Upload live vehicle counts
5. Get phase predictions
6. Feed to signal controllers
```

---

## Troubleshooting

### Issue 1: Training Crashes
**Error:** RuntimeError or OOM

**Solution:**
- Reduce steps_per_episode
- Use CPU (smaller batch)
- Restart Streamlit

### Issue 2: Slow Progress
**Symptom:** Training takes > 1 hour for 100 episodes

**Solution:**
- Use GPU (check CUDA availability)
- Reduce hidden_dim to 32
- Reduce num_heads to 4

### Issue 3: No Charts Generated
**Cause:** Post-training phase failed

**Solution:**
- Check error logs in run folder
- Verify baseline dataset (if using)
- Regenerate manually from Post-Processing tab

### Issue 4: NaN Loss
**Cause:** Reward explosion or gradient overflow

**Solution:**
- Reduce learning rate
- Load checkpoint and resume
- Verify dataset validity

---

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+C` | Stop training (graceful) |
| `R` | Rerun app |
| `C` | Clear cache |

---

## File Management

### Keeping Disk Space

```bash
# List all training runs with size
ls -lh training_runs/

# Delete old runs (keep latest 5)
ls -t training_runs/ | tail -n +6 | xargs rm -rf

# Archive for backup
tar -czf training_runs_backup.tar.gz training_runs/
```

### Backing Up Results

```bash
# Download from UI: Click "Download Run" button
# Manual backup:
cp -r training_runs/run_*/run_artifacts.zip ~/backup/
```

---

## Summary

The Streamlit app provides a complete interface for:
- **Data**: Upload and convert traffic scenarios
- **Training**: Optimize signal control with GAT
- **Analysis**: Review metrics and generate reports
- **Deployment**: Real-time phase prediction

All artifacts are automatically managed and can be downloaded for offline analysis.

