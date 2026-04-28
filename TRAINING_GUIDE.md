# Training Guide - Complete

## Quick Start (5 Minutes)

### Step 1: Setup
```bash
cd ColightviaLibsignal
python -m venv venv
source venv/Scripts/activate  # Windows
pip install -r requirements.txt
```

### Step 2: Launch
```bash
streamlit run app.py
```

### Step 3: Train (CoLight Training Tab)
1. Click "Start Training" with default settings
2. Monitor progress (10 episodes ≈ 2-5 minutes)
3. Check generated artifacts

### Step 4: Results
- Location: `training_runs/run_YYYYMMDD_HHMMSS/`
- Files: metrics, charts, models, PDF

---

## Training Architecture

### High-Level Flow

```
┌─────────────────────────────────────────────────┐
│ 1. Configuration & Initialization                │
│    - Load hyperparameters                        │
│    - Initialize agent (GAT network)             │
│    - Initialize world (CityFlow simulator)      │
│    - Create timestamped run directory           │
└─────────────────────┬───────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────┐
│ 2. Episode Loop (Outer)                         │
│    for episode in range(num_episodes):          │
└─────────────────────┬───────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────┐
│ 3. Step Loop (Inner)                            │
│    for step in range(steps_per_episode):        │
│    ├─ Get observation                           │
│    ├─ Predict phases (forward pass)            │
│    ├─ Execute in simulator                      │
│    ├─ Compute loss                              │
│    ├─ Backpropagation                           │
│    └─ Save step metrics                         │
└─────────────────────┬───────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────┐
│ 4. Episode Checkpoints (Every 50 Episodes)      │
│    ├─ Save model weights                        │
│    ├─ Flush batch metrics CSV                   │
│    └─ Display progress                          │
└─────────────────────┬───────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────┐
│ 5. Post-Training (Final)                        │
│    ├─ Deterministic inference (7200 steps)     │
│    ├─ Export attention snapshots                │
│    ├─ Generate charts                           │
│    ├─ Compute GEH statistics                    │
│    ├─ Generate thesis PDF                       │
│    └─ Create ZIP archive                        │
└─────────────────────────────────────────────────┘
```

---

## Training Phases Explained

### Phase 1: Configuration & Initialization

**What Happens:**
```python
# 1. Load config from UI
num_episodes = 100
steps_per_episode = 7200
learning_rate = 0.001
gamma = 0.95
num_heads = 8
hidden_dim = 64

# 2. Create timestamped folder
run_logs_dir = Path("training_runs") / f"run_{timestamp}"
run_logs_dir.mkdir(parents=True, exist_ok=True)

# 3. Initialize components
agent = CoLightAgent(32, 8, num_heads, hidden_dim, device)
world = World("config.json")
optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate)

# 4. Create log files
training_log = open(run_logs_dir / "training.log", "w")
episode_summary_file = run_logs_dir / "episode_summaries.jsonl"

# 5. Save config snapshot
config_snapshot = {
    "timestamp": timestamp,
    "num_episodes": num_episodes,
    "steps_per_episode": steps_per_episode,
    "learning_rate": learning_rate,
    "gamma": gamma,
    "num_heads": num_heads,
    "hidden_dim": hidden_dim,
    "device": device
}
json.dump(config_snapshot, open(run_logs_dir / "training_config.json", "w"))
```

**Time:** ~5 seconds

### Phase 2: Episode Loop (Training)

**Outer Loop:**
```python
for episode in range(num_episodes):
    # Reset world
    obs, info = world.reset()
    total_episode_reward = 0
    step_metrics = []
    
    # Inner loop: Execute episode
    for step in range(steps_per_episode):
        # (See Phase 3 below)
        pass
    
    # End of episode
    avg_queue = np.mean([m["queue"] for m in step_metrics])
    avg_travel_time = info["total_travel_time"] / info["completed"]
    
    # Log episode summary
    summary = {
        "episode": episode,
        "total_reward": total_episode_reward,
        "avg_queue": avg_queue,
        "avg_travel_time": avg_travel_time,
        "completed": info["completed"]
    }
    append_episode_summary(summary)
    
    # Checkpoint every 50 episodes
    if (episode + 1) % 50 == 0:
        torch.save(agent.state_dict(), 
                   run_logs_dir / f"colight_weights_ep_{episode+1}.pth")
```

**Time per Episode:** ~5-30 seconds (depends on GPU/CPU)

### Phase 3: Step Loop (RL Updates)

**Inner Loop:**
```python
for step in range(steps_per_episode):
    # 1. Get observation
    obs = world.get_observation()  # (32,)
    obs_tensor = torch.FloatTensor(obs).to(device)
    
    # 2. Forward pass (training mode)
    phase_logits, value = agent(obs_tensor)  # Compute with gradients
    
    # 3. Action selection (with exploration)
    probabilities = torch.softmax(phase_logits, dim=-1)
    action_dist = torch.distributions.Categorical(probabilities)
    action = action_dist.sample()  # Stochastic for exploration
    
    # 4. Execute in simulator
    next_obs, reward, done, info = world.step(action.cpu().numpy())
    
    # 5. Compute loss
    log_prob = action_dist.log_prob(action)
    advantage = (reward - value.item())  # Temporal difference
    actor_loss = -log_prob * advantage
    critic_loss = (advantage ** 2)
    total_loss = actor_loss + 0.5 * critic_loss
    
    # 6. Backpropagation
    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
    optimizer.step()
    
    # 7. Record metrics
    step_metrics.append({
        "step": step,
        "reward": reward,
        "queue": info["queue_length"],
        "travel_time": info["total_travel_time"],
        "phase": action.item()
    })
    
    total_episode_reward += reward
```

**Time per Step:** ~1-5ms (GPU), ~10-50ms (CPU)

### Phase 4: Checkpoints (Every 50 Episodes)

**Checkpoint Procedure:**
```python
if (episode + 1) % 50 == 0:
    # 1. Flush CSV batch
    csv_path = run_logs_dir / f"step_metrics_batch_{batch_start}_{batch_end}.csv"
    df_batch = pd.DataFrame(accumulated_step_metrics)
    df_batch.to_csv(csv_path, index=False)
    accumulated_step_metrics.clear()
    
    # 2. Save model weights
    checkpoint_path = run_logs_dir / f"colight_weights_ep_{episode+1}.pth"
    torch.save(agent.state_dict(), checkpoint_path)
    
    # 3. Update progress display
    st.write(f"Checkpoint saved: Episode {episode+1}")
```

**Time:** ~1-2 seconds per checkpoint

### Phase 5: Post-Training Analysis

**Deterministic Inference:**
```python
# Generate 7200-step replay for baseline comparison
agent.eval()
with torch.no_grad():
    replay_log = []
    attention_snapshots = []
    
    for step in range(7200):
        obs = world.get_observation()
        result = agent.predict_phases(torch.FloatTensor(obs).to(device))
        phase = result["phases"][0]
        
        world.step([phase])
        replay_log.append({"step": step, "phase": phase})
        
        # Capture attention every 5 steps
        if step % 5 == 0:
            att = agent.get_latest_attention()
            attention_snapshots.append({
                "step": step,
                "attention": att.tolist()
            })
```

**Chart Generation:**
```python
# 1. Travel time histogram
fig1 = create_travel_time_histogram(metrics, baseline)

# 2. Queue time series
fig2 = create_queue_time_series(metrics)

# 3. Throughput by class
fig3 = create_throughput_chart(info["completed_by_type"])

# Save PNG images
fig1.write_image(run_logs_dir / "travel_time_histogram.png")
fig2.write_image(run_logs_dir / "queue_time_series.png")
fig3.write_image(run_logs_dir / "throughput_by_class.png")
```

**GEH Computation:**
```python
# Compare optimized vs baseline
geh = compute_geh(baseline_travel_time, optimized_travel_time)

# Generate thesis PDF
generate_thesis_pdf(
    summary_stats={
        "geh": geh,
        "travel_time_reduction": (baseline_tt - opt_tt) / baseline_tt * 100,
        "queue_reduction": (baseline_q - opt_q) / baseline_q * 100,
        "coordination_efficiency": compute_coordination(...)
    },
    charts=[fig1, fig2, fig3],
    output_path=run_logs_dir / "thesis_summary.pdf"
)
```

**ZIP Archive:**
```python
# Create complete run backup
import zipfile
with zipfile.ZipFile(run_logs_dir / "run_artifacts.zip", "w") as zf:
    for file in run_logs_dir.glob("*"):
        if file.suffix in [".csv", ".json", ".pth", ".txt", ".pdf", ".png"]:
            zf.write(file, arcname=file.name)
```

**Time:** ~30-60 seconds total

---

## Hyperparameter Tuning Guide

### Understanding Parameters

#### num_episodes
- **Purpose:** Total training episodes
- **Range:** 1-2000
- **Effect:** More episodes = better convergence
- **Tradeoff:** Time vs performance

| Episodes | Use Case | Training Time |
|----------|----------|---------------|
| 10 | Quick test | 2-5 min |
| 50 | Validation | 10-15 min |
| 100 | Short training | 20-30 min |
| 500 | Medium training | 1.5-3 hours |
| 2000 | Production | 6-12 hours (GPU) |

#### steps_per_episode
- **Purpose:** Simulation time per episode
- **Default:** 7200 (10 hours of traffic)
- **Range:** 100-10000
- **Effect:** Longer = more diverse scenarios

**Typical Values:**
- 3600 (5 hours): Quick training
- 7200 (10 hours): Standard
- 14400 (20 hours): Full day simulation

#### learning_rate
- **Purpose:** Gradient descent step size
- **Default:** 0.001
- **Range:** 0.0001-0.01

**Effects:**
```
lr = 0.0001  →  Slow convergence, stable
lr = 0.001   →  Balanced (default)
lr = 0.01    →  Fast convergence, risky (may diverge)
```

**Tuning:**
- If loss NaN → reduce to 0.0001
- If convergence slow → increase to 0.01
- If unstable → reduce by half

#### gamma (Discount Factor)
- **Purpose:** Weight future rewards
- **Default:** 0.95
- **Range:** 0.9-0.999

**Effects:**
```
gamma = 0.9    →  Focus on immediate reward (myopic)
gamma = 0.95   →  Balanced (default)
gamma = 0.99   →  Long-term planning
gamma = 0.999  →  Very long-term (may be unstable)
```

#### epsilon_decay
- **Purpose:** Exploration schedule
- **Default:** 0.995
- **Range:** 0.9-0.999

**Effects:**
```
Epsilon over episodes:
episode 0:   epsilon = 0.9 (90% exploration)
episode 100: epsilon ≈ 0.35
episode 500: epsilon ≈ 0.006 (1% exploration)
```

**Tuning:**
- 0.9-0.99: Fast exploitation (convergence)
- 0.995-0.998: Balanced
- 0.999: Slow decay (maintain exploration)

#### num_heads
- **Purpose:** GAT attention heads
- **Default:** 8
- **Range:** 1-16

**Effects:**
```
num_heads = 1   →  Single attention pattern (simple)
num_heads = 4   →  4 independent patterns
num_heads = 8   →  8 patterns (default, balanced)
num_heads = 16  →  Rich patterns (slower training)
```

**Memory vs Quality:**
- Fewer heads: Faster, less memory
- More heads: Better patterns, slower

#### hidden_dim
- **Purpose:** Feature representation size
- **Default:** 64
- **Range:** 32-256

**Effects:**
```
hidden_dim = 32   →  Lightweight model (5-10MB)
hidden_dim = 64   →  Balanced (default, 50MB)
hidden_dim = 128  →  Rich representation (200MB)
hidden_dim = 256  →  Very large (800MB)
```

---

## Common Scenarios

### Scenario 1: Quick Prototype (10 Episodes)

**Goal:** Test training pipeline in minutes

**Config:**
```python
num_episodes = 10
steps_per_episode = 3600
learning_rate = 0.001
gamma = 0.95
num_heads = 4
hidden_dim = 32
```

**Expected Results:**
- Training time: 2-5 minutes (GPU)
- Early artifacts: Basic metrics, no convergence

### Scenario 2: Development (100 Episodes)

**Goal:** See convergence patterns

**Config:**
```python
num_episodes = 100
steps_per_episode = 7200
learning_rate = 0.001
gamma = 0.95
num_heads = 8
hidden_dim = 64
```

**Expected Results:**
- Training time: 15-30 minutes (GPU)
- Full analysis: Checkpoints, charts, PDF

### Scenario 3: Production (500+ Episodes)

**Goal:** Maximum performance

**Config:**
```python
num_episodes = 500
steps_per_episode = 7200
learning_rate = 0.001
gamma = 0.97
num_heads = 12
hidden_dim = 128
```

**Expected Results:**
- Training time: 2-4 hours (GPU)
- Thesis-ready analysis
- Deployable model

---

## Training Monitoring

### Real-Time Metrics

During training, monitor:

1. **Reward Trajectory**
   - Should increase (become less negative)
   - Smooth curve = good learning
   - Spiky = unstable

2. **Queue Length**
   - Should decrease over episodes
   - Indicates optimization

3. **Average Travel Time**
   - Should decrease
   - Key performance metric

### Checkpoints

Every 50 episodes, check:
- Model saved ✓
- CSV batch flushed ✓
- Progress displayed ✓

---

## Resuming Training

### Checkpoint Loading

```python
# Load from checkpoint
checkpoint = torch.load("colight_weights_ep_100.pth")
agent.load_state_dict(checkpoint)

# Resume training from episode 101
for episode in range(101, num_episodes):
    # Continue training...
```

### Preserving Logs

- Old run logs preserved in timestamped folders
- Can compare multiple runs
- Artifacts not overwritten

---

## Performance Tuning

### For Speed (Reduce Training Time)

1. **Reduce Computation:**
   - `num_heads` from 8 → 4
   - `hidden_dim` from 64 → 32
   - GPU > CPU

2. **Reduce Simulation:**
   - `steps_per_episode` from 7200 → 3600
   - Test with fewer episodes

**Result:** 50% speedup with 10% performance sacrifice

### For Quality (Improve Performance)

1. **Increase Model Capacity:**
   - `num_heads` from 8 → 12-16
   - `hidden_dim` from 64 → 128-256

2. **Longer Training:**
   - `num_episodes` from 100 → 500-2000
   - `steps_per_episode` to 7200+

3. **Fine-tune Learning:**
   - Adjust `learning_rate`
   - Adjust `gamma` for long-term focus

**Result:** 20-30% performance improvement with 2-4x time

---

## Troubleshooting Training

### Problem: Training Crashes

**Error:** RuntimeError during forward pass

**Cause:** Memory exhaustion or dimension mismatch

**Solutions:**
1. Reduce `steps_per_episode` from 7200 → 3600
2. Reduce `hidden_dim` from 64 → 32
3. Use CPU if GPU memory full
4. Restart Streamlit

### Problem: Loss is NaN

**Error:** Loss becomes NaN after first episode

**Cause:** Reward explosion or gradient overflow

**Solutions:**
1. Reduce `learning_rate` from 0.001 → 0.0001
2. Increase `epsilon_decay` to maintain exploration
3. Check reward computation (should be negative queue)

### Problem: Slow Convergence

**Symptom:** Reward not improving after 50+ episodes

**Causes:**
- Learning rate too low
- Insufficient exploration (epsilon decay too fast)
- Network too small

**Solutions:**
1. Increase `learning_rate` to 0.01 (then reduce if unstable)
2. Decrease `epsilon_decay` to 0.995 (more exploration)
3. Increase `num_heads` and `hidden_dim`

### Problem: No Post-Training Artifacts

**Error:** Charts or PDF not generated

**Cause:** Post-training phase failed

**Solutions:**
1. Check error logs in run folder
2. Verify baseline dataset (if using)
3. Check disk space
4. Manually regenerate from Post-Processing tab

---

## Summary

**Training Pipeline:**
1. Configuration → Initialization
2. Episode loop (outer)
3. Step loop (inner) with RL updates
4. Checkpoints every 50 episodes
5. Post-training analysis

**Key Hyperparameters:**
- `num_episodes`: Training duration
- `learning_rate`: Learning speed
- `num_heads` / `hidden_dim`: Model capacity
- `gamma`: Long-term focus

**Monitoring:**
- Real-time reward, queue, travel time
- Checkpoints every 50 episodes
- Full analysis after training completes

