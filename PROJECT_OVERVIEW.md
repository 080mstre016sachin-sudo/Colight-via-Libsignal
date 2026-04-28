# Signal Optimization via CoLight - Project Overview

## Executive Summary

**Signal Optimization via CoLight** is a Graph Attention Network (GAT)-based reinforcement learning system for adaptive traffic signal control. The project optimizes traffic flow at urban intersections using deep learning and multi-agent reinforcement learning principles.

**Key Capabilities:**
- 8-head GAT with 64 hidden dimensions for intersection state representation
- Deterministic phase prediction for real-time signal control
- Automated training artifact persistence (CSV logs, checkpoints, attention exports)
- Post-training analysis with replay inference and baseline comparison
- Real-time optimization interface for live traffic prediction
- Supports up to 8 observed intersections simultaneously

---

## Project Structure

```
SignalOptimizationViaColight/
├── ColightviaLibsignal/          # Main training package
│   ├── app.py                    # Streamlit UI (5 tabs)
│   ├── libsignal/
│   │   ├── agent.py              # CoLight GAT agent
│   │   ├── world.py              # CityFlow backend
│   │   ├── metrics.py            # Performance metrics
│   │   └── converter.py          # SUMO-to-CityFlow conversion
│   ├── requirements.txt           # Dependencies
│   ├── cityflow_output/          # Training datasets
│   └── training_runs/            # Timestamped training logs
├── scripts/                      # Utility scripts
├── cityflow_output/              # CityFlow data files
├── modules/                      # Helper modules
└── README.md                     # Project documentation
```

---

## Core Components

### 1. CoLight Agent (`libsignal/agent.py`)
**Purpose:** Graph Attention Network for traffic signal control

**Key Features:**
- **Architecture:** 
  - Input: Vehicle counts per approach (up to 8 intersections)
  - GAT Layer 1: 8 heads, 64 hidden dimensions
  - GAT Layer 2: 8 heads, 64 hidden dimensions
  - Phase head: Deterministic action selection
  - Value head: Advantage estimation

- **Methods:**
  - `forward()`: Standard forward pass during training with gradient tracking
  - `predict_phases()`: Deterministic inference (no gradients) for real-time control
  - `get_latest_attention()`: Export attention weights for analysis

**Attention Mechanism:**
- Multi-head attention captures intersection dependencies
- Head aggregation via einsum: `einsum("ijh,jhf->ihf")`
- Defensive dimension tracking prevents shape mismatches

### 2. LibSignal World Backend (`libsignal/world.py`)
**Purpose:** CityFlow simulator interface with vehicle tracking

**Key Features:**
- **Intersection Management:**
  - Max observable intersections: 8 (configurable)
  - Signalized traffic light control
  - Vehicle counting by class (car/bus/motorcycle)

- **Key Methods:**
  - `step()`: Execute one simulation step, return observation + reward
  - `get_intersection_ids()`: Ordered list of active intersections
  - `_get_vehicle_type()`: Classify vehicle by ID pattern
  - `_calculate_reward()`: Compute reward from traffic metrics

- **Data Tracking:**
  - Per-step vehicle counts by type
  - Cumulative travel time
  - Queue lengths at intersections
  - Completion rates

### 3. Metrics System (`libsignal/metrics.py`)
**Purpose:** Multi-run performance analysis

**Key Metrics:**
- Average travel time (accumulated_travel_time / completed_vehicles)
- Queue length time series
- Vehicle throughput by class
- Completion rate tracking

---

## Training Architecture

### Training Loop (Streamlit App)
**Location:** `ColightviaLibsignal/app.py` (~1800-2200 lines)

**Flow:**
1. Load configuration (device, episodes, steps, hyperparameters)
2. Initialize agent and world
3. For each episode:
   - Run world for N steps
   - Collect step metrics (travel time, queue, reward)
   - Compute rewards and advantages
   - Backpropagation through GAT
   - Save batch metrics every 50 episodes
4. Post-training: Generate artifacts (replay, attention, charts, PDF)

### Artifact Management

**Timestamped Run Directories:**
Each training run creates: `training_runs/run_YYYYMMDD_HHMMSS/`

**Files Generated:**
- `training.log` - Full execution log
- `training_config.json` - Run configuration snapshot
- `step_metrics_batch_1_50.csv` - First 50 episode metrics
- `step_metrics_batch_51_100.csv` - Episodes 51-100
- `episode_summaries.jsonl` - Per-episode averages (final only)
- `colight_weights_ep_50.pth` - Checkpoints (every 50 episodes)
- `colight_weights_ep_100.pth`
- `final_weights.pth` - Final trained model
- `replay_file.txt` - 7200-step deterministic inference log
- `gat_attention.json` - Attention snapshots (5-step intervals)
- `thesis_summary.pdf` - Analysis with GEH statistics
- Charts: `travel_time_histogram_baseline_vs_colight.png`, etc.
- `run_artifacts.zip` - Complete run bundle for download

---

## Streamlit Interface

### Tab 1: Data Conversion
- Upload SUMO files (roadnet, routes, traffic lights)
- Convert to CityFlow format
- Validate network topology

### Tab 2: Post-Processing
- Load prior training runs
- Generate charts and statistics
- Export analysis results

### Tab 3: CoLight Training (Primary)
- **Configuration:**
  - Device selection (GPU/CPU)
  - Episodes: 1-2000 (updated limit)
  - Steps per episode: 100-10000 (default 7200)
  - Learning rate, gamma, epsilon decay
  - GAT heads (1-16, default 8)
  - Hidden dimensions (32-256, default 64)

- **Data Management Sidebar:**
  - Upload roadnet/flow files
  - Upload baseline metrics for comparison
  - Active dataset tracking

- **Training Controls:**
  - Start training button
  - Real-time progress display
  - Live metric updates
  - Checkpoint monitoring

### Tab 4: Validation & Testing
- Load trained models
- Run inference on test scenarios
- Compare against baseline
- Export performance report

### Tab 5: Real-Time Optimization
- Upload live vehicle counts (from YOLO/BoTSORT)
- Predict optimal signal phases
- Visualize attention heatmaps
- Export control commands

---

## Key Hyperparameters

| Parameter | Range | Default | Purpose |
|-----------|-------|---------|---------|
| num_episodes | 1-2000 | 10 | Training duration |
| steps_per_episode | 100-10000 | 7200 | Simulation length per episode |
| learning_rate | 0.0001-0.01 | 0.001 | Gradient descent step size |
| gamma | 0.9-0.999 | 0.95 | Discount factor |
| epsilon_start | 0.5-1.0 | 0.9 | Initial exploration rate |
| epsilon_end | 0.01-0.3 | 0.05 | Final exploration rate |
| epsilon_decay | 0.9-0.999 | 0.995 | Exploration decay |
| num_heads | 1-16 | 8 | GAT attention heads |
| hidden_dim | 32-256 | 64 | GAT hidden dimensions |

---

## Performance Metrics

### Training Metrics (per step)
- **Step Reward:** -1 × (average queue length at signalized intersections)
- **Travel Time:** Cumulative vehicle travel time
- **Throughput:** Vehicles completed per step
- **Queue Length:** Real-time intersection queue counts

### Post-Training Analysis
- **GEH (Generalized Extreme Value Hypothesis) Statistics:**
  - Measures goodness-of-fit between baseline and optimized metrics
  - Formula: GEH = √(2×(Baseline-Optimized)² / (Baseline+Optimized))
  - GEH < 5: Acceptable match

- **Wait-Time Reduction:** Percentage improvement in average wait time
- **Coordination Efficiency:** Intersection phase coordination quality

---

## Dependencies

### Core ML/RL
- torch >= 2.0.0 (PyTorch)
- numpy >= 1.24.0

### Data & Visualization
- pandas >= 2.0.0
- plotly >= 5.0.0
- matplotlib >= 3.7.0
- seaborn >= 0.13.0
- openpyxl >= 3.1.0

### UI/Simulation
- streamlit >= 1.28.0
- (CityFlow simulator integrated locally)

---

## Getting Started

### 1. Environment Setup
```bash
cd ColightviaLibsignal
python -m venv venv
source venv/Scripts/activate  # Windows
pip install -r requirements.txt
```

### 2. Launch Streamlit App
```bash
streamlit run app.py
```

### 3. Run Training
1. Navigate to "CoLight Training" tab
2. Upload roadnet and flow files (or use default)
3. Configure hyperparameters
4. Click "Start Training"
5. Monitor real-time metrics

### 4. Analyze Results
1. Training artifacts saved in `training_runs/run_*/`
2. View charts, PDF reports, and attention snapshots
3. Download complete run as ZIP

### 5. Real-Time Prediction
1. Switch to "Real-Time Optimization" tab
2. Upload vehicle counts JSON
3. Get phase predictions and attention heatmap
4. Export control commands

---

## Technical Innovations

### 1. GAT Attention Architecture
- Multi-head attention models intersection dependencies
- Einsum-based aggregation preserves full dimensionality
- Defensive tracking prevents dimension drift

### 2. Automated Artifact Management
- Timestamped isolation prevents cross-run contamination
- CSV rotation (50-episode batches) for memory efficiency
- Checkpoint every 50 episodes + final model
- Post-training inference with attention capture

### 3. Real-Time Capability
- Deterministic inference (no gradients) for low-latency prediction
- Stateless phase prediction per cycle
- Live attention visualization for explainability

### 4. Comprehensive Analysis
- Multi-baseline comparison framework
- GEH statistics for rigorous evaluation
- Thesis PDF generation for academic submission
- ZIP bundle export for complete run archival

---

## Future Enhancements

1. **Multi-Agent Coordination:** Independent agents per intersection
2. **Curriculum Learning:** Gradually increase traffic complexity
3. **Transfer Learning:** Pre-train on synthetic data, fine-tune on real
4. **Graph Neural Networks:** Enhanced intersection dependency modeling
5. **Cloud Integration:** Distributed training on GPU clusters

---

## Citation

If you use this project in academic work, please cite:

```
Signal Optimization via CoLight - Graph Attention Network for Adaptive Traffic Control
https://github.com/[repository]
```

---

## Support & Documentation

- **Main README:** [README.md](README.md)
- **Architecture Details:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **API Reference:** [API_REFERENCE.md](API_REFERENCE.md)
- **Training Guide:** [TRAINING_GUIDE.md](TRAINING_GUIDE.md)
- **Troubleshooting:** [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

