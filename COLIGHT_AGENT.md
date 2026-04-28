# CoLight Agent Implementation Guide

## Overview

The CoLight Agent (`libsignal/agent.py`) implements a Graph Attention Network (GAT) for learning adaptive traffic signal control policies. It combines deep reinforcement learning with attention mechanisms to capture complex intersection dependencies.

---

## Architecture Details

### 1. GAT Layer Implementation

**Purpose:** Multi-head attention over intersection graph

**Key Components:**

```
Input: h (num_nodes, in_features)
└─ Linear Transform Wh (num_nodes, num_heads × features_per_head)
   └─ Reshape (num_nodes, num_heads, features_per_head)
      ├─ Compute attention scores
      ├─ Apply softmax per head
      └─ Weighted aggregation (einsum)
         └─ Output (num_nodes, num_heads, out_features_per_head)
```

**Attention Computation:**

1. **Feature Transformation:**
   - Linear layer: `h_transformed = h @ W` 
   - Shape: `(num_nodes, num_heads * features_per_head)`

2. **Multi-Head Splitting:**
   - Reshape to `(num_nodes, num_heads, features_per_head)`
   - Each head operates independently

3. **Attention Score Calculation:**
   - Compute pairwise similarity: `a[i,j] = softmax(scores[i,j] per head)`
   - Scores depend on nodes i and j features

4. **Weighted Aggregation:**
   - Use einsum for efficient computation
   - `einsum("ijh,jhf->ihf")` - dimension-preserving aggregation
   - Output: `(num_nodes, num_heads, out_features_per_head)`

5. **Head Combination:**
   - Concatenate or average across heads
   - Feed through non-linearity (ReLU)

### 2. CoLight Agent Architecture

```
Input (8 intersections, 4 approaches each = 32 features)
│
├─ Preprocessing: Normalize vehicle counts
│
├─ GAT Layer 1
│  ├─ Linear: 32 → (8 heads × 8 features) = 64 hidden dim
│  ├─ Multi-head attention
│  └─ Output: (8 nodes, 64 dim)
│
├─ GAT Layer 2
│  ├─ Linear: 64 → (8 heads × 8 features) = 64 hidden dim
│  ├─ Multi-head attention
│  └─ Output: (8 nodes, 64 dim)
│
├─ Phase Head (Actor)
│  ├─ Linear: 64 → num_phases (8)
│  └─ Output: Phase logits per intersection
│
├─ Value Head (Critic)
│  ├─ Linear: 64 → 1
│  └─ Output: State value estimate
│
└─ Output
   ├─ phases: (num_nodes,) - deterministic phase indices
   └─ values: (1,) - advantage for training
```

---

## Core Methods

### `__init__(observation_size, num_phases, num_heads=8, hidden_dim=64, device='cpu')`

**Initialize the CoLight agent**

**Parameters:**
- `observation_size` (int): Feature dimension (e.g., 32 for 8 intersections)
- `num_phases` (int): Number of signal phases per intersection (typically 8)
- `num_heads` (int): GAT attention heads (1-16, default 8)
- `hidden_dim` (int): Hidden layer dimension (32-256, default 64)
- `device` (str): 'cuda' or 'cpu'

**Initialization:**
```python
self.gat1 = GATLayer(observation_size, hidden_dim, num_heads)
self.gat2 = GATLayer(hidden_dim, hidden_dim, num_heads)
self.phase_head = Linear(hidden_dim, num_phases)
self.value_head = Linear(hidden_dim, 1)
self.last_attention_heads = None  # For export
```

### `forward(observation)`

**Standard forward pass with gradient tracking (training)**

**Parameters:**
- `observation` (Tensor): Shape `(num_nodes, features)`

**Process:**
```
1. x = gat1(observation)      # (num_nodes, hidden_dim)
   - Captures first-order intersection dependencies
   - Store: self.last_attention_heads = heads from gat1

2. x = gat2(x)                # (num_nodes, hidden_dim)
   - Captures second-order dependencies
   - Store: self.last_attention_heads = heads from gat2

3. phase_logits = phase_head(x)  # (num_nodes, num_phases)
4. value = value_head(x)         # (1,)

Return: (phase_logits, value)
```

**Returns:**
- `phase_logits` (Tensor): Raw action scores per intersection
- `value` (Tensor): Advantage estimate for training

### `predict_phases(observation)`

**Deterministic inference for real-time control (no gradients)**

**Parameters:**
- `observation` (Tensor): Vehicle counts per intersection

**Process:**
```python
with torch.no_grad():
    phase_logits, _ = self.forward(observation)
    phases = phase_logits.argmax(dim=-1).cpu().numpy()

Return: {"phases": phases, "values": value_tensor}
```

**Returns:**
- `dict` with keys:
  - `"phases"`: (num_nodes,) array of phase indices
  - `"values"`: State value for analysis

**Key Feature:** Deterministic (argmax) - always selects best phase, enabling reproducible control

### `get_latest_attention(aggregate_heads=True)`

**Export attention weights for visualization**

**Parameters:**
- `aggregate_heads` (bool): If True, average across heads; if False, return per-head

**Process:**
```python
if self.last_attention_heads is None:
    return None

attention = self.last_attention_heads  # (num_nodes, num_nodes, num_heads)

if aggregate_heads:
    attention = attention.mean(dim=-1)  # (num_nodes, num_nodes)

return attention.cpu().numpy()
```

**Returns:**
- `ndarray`: 
  - Aggregated: `(num_nodes, num_nodes)` - intersection dependency matrix
  - Per-head: `(num_nodes, num_nodes, num_heads)` - head-wise attention

**Use Case:** Heatmap visualization showing which intersections influence each other

---

## GATLayer Internals

### Forward Pass

**Input:** `h` (num_nodes, in_features)

**Step 1: Linear Transformation**
```python
h_transformed = self.linear(h)  # (num_nodes, num_heads * features_per_head)
h_transformed = h_transformed.reshape(num_nodes, num_heads, -1)
# Shape: (num_nodes, num_heads, features_per_head)
```

**Step 2: Attention Score Computation**
```python
# For each head, compute pairwise attention scores
scores = compute_attention_scores(h_transformed)  # (num_nodes, num_nodes, num_heads)
attention_weights = softmax(scores, dim=1)  # Normalize per destination
```

**Step 3: Aggregation (Einsum)**
```python
# Dimension-preserving aggregation
output = einsum("ijh,jhf->ihf", attention_weights, value_matrix)
# (num_nodes, num_nodes, num_heads) @ (num_nodes, features, num_heads)
# Result: (num_nodes, num_heads, out_features)
```

**Step 4: Output Processing**
```python
output = output.reshape(num_nodes, -1)  # (num_nodes, num_heads * out_features)
output = self.output_linear(output)      # (num_nodes, out_features)
output = relu(output)                    # Non-linearity
self.last_attention_heads = attention_weights.detach().cpu()  # Store for export
```

### Defensive Dimension Handling

**Problem:** Shape mismatches between GAT layers if dimensions drift

**Solution:**
1. **Requested Output Features Tracking:**
   ```python
   self.requested_out_features = out_features
   ```

2. **Pad/Truncate on Dimension Mismatch:**
   ```python
   if actual_dim < requested_dim:
       output = pad(output, (0, requested_dim - actual_dim))
   elif actual_dim > requested_dim:
       output = output[:, :requested_dim]
   ```

3. **Shape Validation:**
   - Assert input/output shapes match expected values
   - Log warnings on dimension mismatches
   - Fail gracefully with informative errors

---

## Training Loop Integration

### Step-by-Step Training

**Per-Step Process (inside episode loop):**

```python
# 1. Get observation from world
observation = world.get_observation()  # (num_nodes, features)
observation_tensor = torch.FloatTensor(observation).to(device)

# 2. Forward pass (gradient tracking ON)
phase_logits, value = agent(observation_tensor)

# 3. Action selection
probabilities = softmax(phase_logits, dim=-1)
action_dist = Categorical(probabilities)
action = action_dist.sample()  # Stochastic (exploration)

# 4. Execute action in environment
next_observation, reward, done, info = world.step(action.cpu().numpy())

# 5. Compute loss
log_prob = action_dist.log_prob(action)
advantage = (reward - value.detach())
actor_loss = -log_prob * advantage
critic_loss = (advantage ** 2).mean()
total_loss = actor_loss + critic_loss

# 6. Backpropagation
optimizer.zero_grad()
total_loss.backward()
optimizer.step()

# 7. Store metrics
metrics['reward'].append(reward)
metrics['phase'].append(action.cpu().item())
```

### Checkpoint Management

**Every 50 Episodes:**
```python
if episode % 50 == 0:
    checkpoint_path = f"colight_weights_ep_{episode}.pth"
    torch.save(agent.state_dict(), checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")
```

**Final Model:**
```python
torch.save(agent.state_dict(), "final_weights.pth")
```

---

## Post-Training Inference

### Deterministic Replay (7200 steps)

**Purpose:** Generate baseline for comparison and attention export

**Process:**

```python
agent.eval()
with torch.no_grad():
    observations = []
    phases = []
    attention_snapshots = []
    
    for step in range(7200):
        obs = world.get_observation()
        observations.append(obs)
        
        # Predict phases
        result = agent.predict_phases(torch.FloatTensor(obs).to(device))
        phase = result["phases"][0]
        phases.append(phase)
        
        # Step world
        world.step([phase])
        
        # Capture attention every 5 steps
        if step % 5 == 0:
            att = agent.get_latest_attention(aggregate_heads=False)
            attention_snapshots.append({
                "step": step,
                "attention": att.tolist()
            })
    
    # Export
    save_replay_txt(phases, "replay_file.txt")
    save_attention_json(attention_snapshots, "gat_attention.json")
```

### Attention Export Format

**File:** `gat_attention.json`

```json
[
  {
    "step": 0,
    "attention": [  # (num_intersections, num_intersections, num_heads)
      [
        [0.8, 0.5, 0.3, 0.2, 0.1, 0.4, 0.6, 0.2],  # Head 1
        [0.7, 0.6, 0.4, 0.3, 0.2, 0.3, 0.5, 0.1],  # Head 2
        ...
      ],
      ...
    ]
  },
  ...
]
```

**Interpretation:**
- `attention[i][j][h]` = How much intersection i attends to j in head h
- Values: 0 = no attention, 1 = full attention
- Per-head patterns reveal specialized dependencies

---

## Hyperparameter Tuning

### Effects on Training

| Parameter | Effect | Recommendation |
|-----------|--------|-----------------|
| `num_heads` | More heads = richer attention patterns but slower training | Start: 8, Range: 4-16 |
| `hidden_dim` | Larger = more expressive but higher memory | Start: 64, Range: 32-256 |
| `learning_rate` | Too high = divergence, too low = slow convergence | Start: 0.001, Range: 0.0001-0.01 |
| `gamma` | Discount future rewards; higher = long-term focus | Start: 0.95, Range: 0.9-0.999 |
| `epsilon_decay` | Exploration schedule; higher = slower decay | Start: 0.995, Range: 0.9-0.999 |

---

## Common Issues & Solutions

### Issue 1: Shape Mismatch Error
**Error:** `RuntimeError: mat1 and mat2 shapes cannot be multiplied`

**Cause:** Dimension drift in GAT layers

**Solution:**
- Verify `num_heads` divides `hidden_dim` evenly
- Use defensive pad/truncate (already implemented)
- Check world provides consistent observation size

### Issue 2: NaN Loss
**Error:** Training loss becomes NaN

**Cause:** Reward explosion or gradient overflow

**Solution:**
- Clip rewards: `reward = np.clip(reward, -100, 0)`
- Use gradient clipping: `torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)`
- Reduce learning rate

### Issue 3: Slow Training
**Cause:** CPU inference, too many intersections, small batch size

**Solution:**
- Use GPU: `device='cuda'`
- Limit intersections to 4-6 initially
- Increase `steps_per_episode` for longer training

---

## Performance Metrics

### Training Metrics

**Per-Episode Average:**
- Cumulative reward (sum of step rewards)
- Average queue length
- Average travel time
- Vehicles completed

### Post-Training Analysis

**Replay Statistics:**
- Queue profile (min, max, mean, std)
- Travel time distribution
- Phase transition frequency
- Attention entropy (uniformity of attention)

---

## API Summary

| Method | Input | Output | Purpose |
|--------|-------|--------|---------|
| `forward()` | observation tensor | (phases, values) | Training forward pass |
| `predict_phases()` | observation | dict with phases/values | Real-time inference |
| `get_latest_attention()` | aggregate flag | attention array | Export for visualization |

---

## Example Usage

```python
import torch
from libsignal.agent import CoLightAgent

# Initialize agent
agent = CoLightAgent(
    observation_size=32,
    num_phases=8,
    num_heads=8,
    hidden_dim=64,
    device='cuda'
)

# Training loop
optimizer = torch.optim.Adam(agent.parameters(), lr=0.001)

for episode in range(100):
    observation = get_observation()  # From world
    obs_tensor = torch.FloatTensor(observation).to('cuda')
    
    # Forward pass
    phases, value = agent(obs_tensor)
    
    # Compute loss and backprop
    loss = compute_loss(phases, value, reward)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Real-time inference
agent.eval()
result = agent.predict_phases(obs_tensor)
phases = result["phases"]

# Export attention
attention = agent.get_latest_attention(aggregate_heads=True)
visualize_heatmap(attention)
```

