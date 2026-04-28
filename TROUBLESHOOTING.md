# Troubleshooting Guide

## Quick Diagnosis

### My app won't start

**Error:** `ModuleNotFoundError`, `ImportError`, or blank page

**Diagnosis:**
```bash
# Check Python version
python --version  # Should be 3.8+

# Check virtual environment
pip list | grep streamlit  # Should show streamlit

# Check torch installation
python -c "import torch; print(torch.__version__)"
```

**Solutions:**

1. **Reinstall dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Verify CUDA (if using GPU)**
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   python -c "import torch; print(torch.cuda.get_device_name(0))"
   ```

3. **Clear Streamlit cache**
   ```bash
   streamlit cache clear
   ```

4. **Restart terminal and venv**
   ```bash
   # Kill any hung Streamlit processes
   # Reactivate venv
   # Re-run streamlit run app.py
   ```

---

## Training Issues

### Training crashes immediately

**Error:** RuntimeError in GAT layer or forward pass

**Root Causes:**
1. Dimension mismatch between observation and model
2. GPU memory exhausted
3. Invalid observation from simulator

**Diagnosis:**
```bash
# Check available GPU memory
nvidia-smi  # Windows/Linux GPU users
```

**Solutions:**

1. **Reduce complexity**
   ```
   Set: steps_per_episode = 3600 (not 7200)
   Set: hidden_dim = 32 (not 64)
   Set: num_heads = 4 (not 8)
   ```

2. **Use CPU**
   ```
   Set: Device = CPU
   (Will be slower but requires less memory)
   ```

3. **Check observation size**
   ```python
   # Verify observation matches expected size
   expected_size = num_intersections * 4  # (e.g., 8*4=32)
   # If network has fewer intersections, observation will be padded to 32
   ```

---

### Loss becomes NaN

**Error:** Training starts but loss quickly becomes NaN

**Root Cause:** Exploding gradients or reward values become infinity

**Diagnosis:**
```python
# Check reward computation
# Reward = -1 * queue_length (should be negative)
# If queue_length is very large, reward explodes
```

**Solutions:**

1. **Reduce learning rate**
   ```
   Set: learning_rate = 0.0001 (not 0.001)
   ```

2. **Add gradient clipping** (already in code)
   ```
   Verify: torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
   ```

3. **Check reward normalization**
   ```python
   # Clip rewards if too large
   reward = np.clip(reward, -1000, 0)  # Bounded
   ```

4. **Verify dataset**
   ```bash
   # Check that flow.json and roadnet.json are valid
   python -c "import json; json.load(open('flow.json'))"
   ```

---

### Training is very slow

**Symptom:** 1 episode takes > 30 seconds (GPU) or > 2 minutes (CPU)

**Root Causes:**
1. Using CPU instead of GPU
2. Large observation/model size
3. System resource contention

**Diagnosis:**
```bash
# Check if GPU is being used
nvidia-smi  # Should show streamlit python process

# Check system load
top  # (Linux) or Task Manager (Windows)
```

**Solutions:**

1. **Force GPU usage**
   ```python
   # In sidebar:
   Set: Device = GPU
   # Verify: Should see "GPU: [GPU Name]"
   ```

2. **Reduce model size**
   ```
   hidden_dim = 32
   num_heads = 4
   steps_per_episode = 3600
   ```

3. **Close other applications**
   - Close browser tabs
   - Close VS Code
   - Dedicated GPU machine

**Expected Speed (GPU):**
- 10 episodes: 2-5 minutes
- 100 episodes: 20-30 minutes
- 500 episodes: 2-4 hours

---

### No progress (reward not improving)

**Symptom:** Average reward stays constant or gets worse over episodes

**Root Causes:**
1. Learning rate too low
2. Exploration rate decaying too fast
3. Model architecture too small
4. Convergence already reached

**Diagnosis:**
```python
# Check epsilon decay trajectory
epsilon_decay = 0.995
initial_epsilon = 0.9

for episode in range(100):
    epsilon = initial_epsilon * (epsilon_decay ** episode)
    print(f"Episode {episode}: epsilon = {epsilon:.4f}")

# Episode 0:   0.9000
# Episode 10:  0.8585
# Episode 100: 0.0061  (Very low!)
```

**Solutions:**

1. **Increase exploration**
   ```
   Set: epsilon_decay = 0.999 (was 0.995)
   This slows exploration decay
   ```

2. **Increase learning rate** (cautiously)
   ```
   Set: learning_rate = 0.005 (was 0.001)
   Monitor for NaN (if happens, reduce back)
   ```

3. **Increase model capacity**
   ```
   Set: num_heads = 12 (was 8)
   Set: hidden_dim = 128 (was 64)
   ```

4. **Run longer**
   ```
   Set: num_episodes = 500 (was 100)
   Need time for convergence
   ```

---

## Dataset Issues

### Upload fails with "Invalid format"

**Error:** Cannot parse roadnet.json or flow.json

**Root Cause:** File corrupted or wrong format

**Diagnosis:**
```bash
# Validate JSON files
python -c "import json; json.load(open('roadnet.json'))"
python -c "import json; json.load(open('flow.json'))"
```

**Solutions:**

1. **Re-download files**
   - Download from original SUMO converter
   - Check file sizes (should be > 1KB)

2. **Convert from SUMO**
   ```
   Go to: Tab 1 - Data Conversion
   Upload: Network.net.xml, *.rou.xml, traffic_lights.add.xml
   Click: Convert
   ```

3. **Use default dataset**
   ```
   Leave upload empty
   System uses built-in Kathmandu dataset
   ```

---

### Observation size mismatch

**Error:** "observation size 28 != expected 32"

**Root Cause:** Network has fewer than 8 signalized intersections

**Diagnosis:**
```python
# Count signalized intersections
import json
roadnet = json.load(open("roadnet.json"))
sig_intersections = [i for i in roadnet["intersections"] 
                     if i.get("has_traffic_light")]
print(f"Found {len(sig_intersections)} signalized intersections")
```

**Solution:**
- If < 8 intersections: Observation automatically padded with zeros
- Agent should handle this transparently
- If error persists: Check roadnet format

---

### No vehicles moving

**Symptom:** Average travel time stays at 0, no completions

**Root Causes:**
1. Routes invalid or incomplete
2. Traffic lights stuck (not changing phases)
3. Network topology broken

**Diagnosis:**
```bash
# Check routes file
wc -l flow.json  # Should have > 100 vehicle entries

# Verify traffic light configuration
grep -c "tlLogic" traffic_lights.add.xml
```

**Solutions:**

1. **Re-generate routes** (via Data Conversion tab)
   ```
   Upload SUMO files
   Let converter create fresh routes
   ```

2. **Check network connectivity**
   ```python
   # Verify all intersections connected
   # Check roadnet.json for break in network
   ```

3. **Increase simulation duration**
   ```
   Vehicles need time to enter and traverse
   Set: steps_per_episode = 7200 (minimum)
   ```

---

## File & Storage Issues

### "No space left on device"

**Error:** Training stops with OSError

**Root Cause:** Disk full from training logs/models

**Diagnosis:**
```bash
# Check disk space
du -sh *  # (Linux/Mac)
dir /s    # (Windows)
```

**Solutions:**

1. **Clean old runs**
   ```bash
   # Keep latest 3 runs
   ls -t training_runs/ | tail -n +4 | xargs rm -rf
   ```

2. **Archive to external drive**
   ```bash
   tar -czf backup.tar.gz training_runs/
   rm -rf training_runs/*
   ```

3. **Reduce checkpoint frequency**
   - Edit app.py: Change `if episode % 50 == 0` → `if episode % 100 == 0`

---

### Charts not generating

**Error:** Post-training: "Failed to generate charts"

**Root Causes:**
1. Missing baseline CSV
2. Metrics corrupted
3. Disk space full

**Diagnosis:**
```bash
# Check run folder
ls -la training_runs/run_*/
# Should have: step_metrics_*.csv, training_config.json

# Verify CSV format
head training_runs/run_*/step_metrics_batch*.csv
```

**Solutions:**

1. **Regenerate manually**
   ```
   Go to: Tab 2 - Post-Processing
   Select: Failed run
   Click: Generate Charts
   ```

2. **Check baseline**
   ```
   If using baseline comparison:
   Verify: Baseline CSV uploaded to Data Management
   Format: Must match training metrics structure
   ```

3. **Clear Streamlit cache**
   ```bash
   streamlit cache clear
   ```

---

### PDF generation fails

**Error:** "Cannot create PDF" or blank PDF

**Root Causes:**
1. Missing fonts (Times New Roman)
2. Chart data corrupted
3. Memory exhausted

**Solutions:**

1. **Install fonts** (Windows)
   ```bash
   # Ensure Times New Roman is installed
   # Windows: Usually pre-installed
   # Linux: sudo apt-get install ttf-liberation
   ```

2. **Regenerate with smaller charts**
   ```python
   # Edit app.py: Reduce chart resolution
   # from: dpi=300 → dpi=100
   ```

3. **Free memory**
   ```bash
   # Restart Streamlit
   streamlit cache clear
   ```

---

## Real-Time Optimization Issues

### "Invalid vehicle counts format"

**Error:** Real-time tab rejects uploaded JSON

**Root Cause:** Wrong JSON structure

**Correct Format:**
```json
{
    "vehicle_counts": {
        "101": {"N": 5, "S": 3, "E": 7, "W": 2},
        "102": {"N": 4, "S": 6, "E": 3, "W": 1},
        ...
    }
}
```

**Solutions:**
1. Match exact JSON structure above
2. Ensure all 8 intersections have 4 directions (N,S,E,W)
3. Use provided template

---

### Phase predictions all the same

**Symptom:** All predictions are phase 0 (or same phase)

**Root Causes:**
1. Model not loaded correctly
2. Checkpoint corrupted
3. Agent in training mode (not eval)

**Diagnosis:**
```bash
# Check checkpoint file
ls -lh training_runs/run_*/final_weights.pth
# Should be > 1MB
```

**Solutions:**

1. **Reload model**
   ```
   Go to Real-Time tab
   Click: Refresh Model
   Verify: "Model loaded successfully"
   ```

2. **Use different checkpoint**
   ```
   If final_weights.pth corrupted:
   Try: colight_weights_ep_100.pth (from Post-Processing)
   ```

---

## Configuration Issues

### "Invalid hyperparameter"

**Error:** Streamlit shows validation error

**Likely Issues:**
- Number out of valid range
- Wrong data type

**Solutions:**

1. **Check ranges**
   | Parameter | Min | Max |
   |-----------|-----|-----|
   | Episodes | 1 | 2000 |
   | Steps | 100 | 10000 |
   | LR | 0.0001 | 0.01 |
   | Gamma | 0.9 | 0.999 |

2. **Verify data types**
   - Episodes: Integer
   - Learning Rate: Decimal
   - Gamma: Decimal (0.0-1.0)

---

## Getting Help

### Debug Information to Collect

When reporting issues, include:

1. **System Info**
   ```bash
   python --version
   nvidia-smi  # (if GPU)
   streamlit --version
   ```

2. **Error Log**
   ```bash
   # From terminal where streamlit runs
   Copy full error message including stack trace
   ```

3. **Run Config**
   ```bash
   # From training_runs/run_*/training_config.json
   Paste configuration used
   ```

4. **File Integrity**
   ```bash
   ls -la training_runs/run_*/
   # List all generated files
   ```

---

## Performance Optimization Checklist

- [ ] Using GPU (not CPU)
- [ ] hidden_dim = 32-64 (not 256)
- [ ] num_heads = 4-8 (not 16)
- [ ] steps_per_episode ≤ 7200
- [ ] No other applications running
- [ ] Sufficient disk space (> 10GB)
- [ ] Sufficient RAM (> 8GB)

---

## Common Error Messages

| Error | Cause | Solution |
|-------|-------|----------|
| `Shape mismatch` | Observation size wrong | Check observation generation |
| `NaN loss` | Exploding gradients | Reduce learning rate |
| `CUDA out of memory` | GPU memory full | Reduce model size |
| `FileNotFoundError` | Missing config file | Upload roadnet/flow |
| `No module named torch` | PyTorch not installed | `pip install torch` |
| `Streamlit app crashed` | Unhandled exception | Check terminal output |

---

## When All Else Fails

### Full Reset

```bash
# 1. Kill Streamlit
Ctrl+C  # (in terminal)

# 2. Clear cache
streamlit cache clear

# 3. Reinstall dependencies
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall

# 4. Restart
streamlit run app.py
```

### Fresh Start

```bash
# Remove all training artifacts (WARNING: Deletes data!)
rm -rf training_runs/*

# Reactivate venv
source venv/Scripts/activate

# Launch
streamlit run app.py
```

---

## Support Resources

- **API Reference:** [API_REFERENCE.md](API_REFERENCE.md)
- **Training Guide:** [TRAINING_GUIDE.md](TRAINING_GUIDE.md)
- **Streamlit Docs:** https://docs.streamlit.io
- **PyTorch Docs:** https://pytorch.org/docs

---

## Summary

**Most Common Issues:**
1. GPU not detected → Check CUDA installation
2. Training crashes → Reduce model size
3. Loss is NaN → Reduce learning rate
4. Slow training → Use GPU, reduce steps
5. Charts fail → Check metrics CSV validity

**Quick Recovery:**
- Restart Streamlit
- Clear cache
- Reduce hyperparameters
- Use default dataset

