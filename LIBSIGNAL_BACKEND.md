# LibSignal Backend - CityFlow Simulator Interface

## Overview

The LibSignal backend (`libsignal/world.py`) provides a Python interface to the CityFlow traffic simulator. It manages vehicle tracking, signal control, observation generation, and reward computation.

---

## System Architecture

```
┌─────────────────────────────────────────────┐
│  CityFlow Simulator (C++ Core)              │
│  - Vehicle dynamics                         │
│  - Network topology                         │
│  - Collision detection                      │
└──────────────▲──────────────────────────────┘
               │ (JSON config, flow)
┌──────────────▼──────────────────────────────┐
│  LibSignal World (Python Interface)         │
│  - Observation generation                   │
│  - Vehicle tracking (by type)               │
│  - Reward computation                       │
│  - Signal phase control                     │
└─────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────┐
│  CoLight Agent (Reinforcement Learning)     │
│  - Phase decision (per intersection)        │
│  - Gradient-based training                  │
└─────────────────────────────────────────────┘
```

---

## Key Configuration

### Network Constraints

```python
MAX_OBSERVATION_INTERSECTIONS = 8  # Configurable limit

# Per-intersection limits (from config.json)
max_vehicle_count_per_lane = 50      # Cars per lane
average_vehicle_length = 5.0          # Meters
num_approaches_per_intersection = 4   # Typical grid layout
```

### Vehicle Classification

**Supported Types:**
- **Car:** Personal vehicles (IDs: typical patterns)
- **Bus:** Public transport (IDs: bus-specific patterns)
- **Motorcycle:** Two-wheelers (IDs: motorcycle patterns)

**ID Pattern Detection:** Vehicles classified by ID prefix (configurable per scenario)

---

## Core Components

### 1. Vehicle Type Tracking

**Data Structure:**
```python
self.completed_vehicle_types = {
    "car": 0,
    "bus": 0,
    "motorcycle": 0,
    "other": 0
}

# Per-step tracking
self.step_completed_vehicle_types = {
    "car": 0,
    "bus": 0,
    "motorcycle": 0,
    "other": 0
}
```

**Update Process:**
```python
# Each step
for vehicle_id in newly_completed_vehicles:
    vehicle_type = self._get_vehicle_type(vehicle_id)
    self.completed_vehicle_types[vehicle_type] += 1
    self.step_completed_vehicle_types[vehicle_type] += 1
    self.total_travel_time += vehicle.travel_time
```

### 2. Observation Generation

**Pipeline:**

```
Step 1: Get Active Intersections
├─ Fetch all signalized intersections
├─ Sort by: signalization priority → ID
└─ Limit to max_observation_intersections (8)

Step 2: Per-Intersection Features
├─ Vehicle count per approach (4 values per intersection)
├─ Queue length per approach
├─ Current phase duration
└─ Average speed

Step 3: Concatenate
└─ observation = [int0_app0, int0_app1, ..., int7_app3]
   Shape: (32,) for 8 intersections × 4 approaches
```

**Observation Normalization:**
```python
normalized_obs = min(vehicle_count, MAX_LANE_CAPACITY) / MAX_LANE_CAPACITY
# Range: [0, 1] per approach
```

**Returns:**
```python
{
    "observation": ndarray(32,),      # Vehicle counts
    "completed_by_type": {             # Per-type completions
        "car": 127,
        "bus": 15,
        "motorcycle": 8
    },
    "step_completed_by_type": {        # Current step only
        "car": 2,
        "bus": 0,
        "motorcycle": 1
    },
    "total_travel_time": 45230.5,      # Cumulative
    "queue_length": 234                # Total vehicles waiting
}
```

### 3. Reward Computation

**Formula:**
```
reward = -1.0 × (sum of queue lengths at all observed intersections)
```

**Rationale:**
- Negative reward encourages clearing queues
- Linear scaling with queue size
- Aligned with real traffic optimization goal

**Example:**
```python
# If 5 vehicles waiting at int0, 8 at int1, 3 at int2
total_queue = 5 + 8 + 3 = 16
reward = -16  # Agent gets negative reward for long queues
```

### 4. Phase Control

**Structure:**
```python
# Each intersection has up to 8 phases
phases = [
    "NS_straight",           # 0: North-south through
    "NS_left_turn",          # 1: North-south left turn
    "EW_straight",           # 2: East-west through
    "EW_left_turn",          # 3: East-west left turn
    "NS_protected_left",     # 4: Protected left turn NS
    "EW_protected_left",     # 5: Protected left turn EW
    "NS_all_red",            # 6: All red (safety)
    "EW_all_red"             # 7: All red (safety)
]

# Agent selects one phase per step per intersection
# Duration: typically 5-10 seconds per phase
```

**Control Pipeline:**
```python
def step(actions):
    """
    actions: (num_intersections,) array of phase indices
    
    Process:
    1. Set phase for each intersection
    2. Advance CityFlow simulation by 1 second
    3. Count completed vehicles
    4. Accumulate metrics
    5. Generate new observation
    """
```

---

## API Reference

### `__init__(config_path, world_config_path=None)`

**Initialize CityFlow world interface**

**Parameters:**
- `config_path` (str): Path to config.json (network topology)
- `world_config_path` (str, optional): CityFlow-specific config

**Initialization:**
```python
self.eng = CityFlow(config_path)
self.completed_vehicles = 0
self.total_travel_time = 0.0
self.max_observation_intersections = 8  # From config
self.completed_vehicle_types = {...}
```

### `step(actions)`

**Execute one simulation step**

**Parameters:**
- `actions` (ndarray): Shape (num_intersections,) - phase indices [0, num_phases)

**Process:**
```python
1. Apply actions to intersections
2. Advance CityFlow by 1 second
3. Query completed vehicles
   ├─ For each: classify by type
   ├─ Update: completed_vehicle_types[type] += 1
   └─ Sum: total_travel_time += vehicle.travel_time
4. Compute reward from current queue lengths
5. Generate observation
6. Return step data
```

**Returns:**
```python
{
    "observation": ndarray(32,),
    "reward": float,
    "done": bool,  # Episode termination flag
    "info": {
        "completed_by_type": {...},
        "step_completed_by_type": {...},
        "total_travel_time": float,
        "queue_length": int,
        "intersection_ids": [int, ...]
    }
}
```

### `get_observation()`

**Get current state without advancing**

**Returns:**
```python
ndarray(num_intersections * 4,)  # Vehicle counts normalized
```

### `get_intersection_ids(limit=None)`

**Get list of observable intersections**

**Parameters:**
- `limit` (int, optional): Max intersections to return (default: max_observation_intersections)

**Returns:**
```python
[123, 145, 167, 189, 201, 223, 245, 267]  # Intersection IDs
```

**Order:** Signalized priority → ID ascending

### `reset()`

**Reset simulator to initial state**

**Process:**
```python
1. Unload current scenario
2. Clear vehicle tracking
3. Reset completed counts
4. Reload initial network
5. Return first observation
```

**Returns:**
```python
{
    "observation": ndarray,
    "info": {"completed_by_type": {...}}
}
```

---

## Data Flow Example

### Single Step Trace

```
Initial State:
├─ Active intersections: [101, 102, 103, 104, 105, 106, 107, 108]
├─ Vehicle counts: [5, 3, 7, 2, 4, 6, 3, 1]
└─ Observation: [5/50, 3/50, ..., 1/50] = [0.1, 0.06, 0.14, 0.04, ...]

Agent Decision:
├─ Input observation to CoLight
├─ Get phase predictions
└─ Phases selected: [0, 1, 2, 3, 4, 5, 6, 7]

CityFlow Execution:
├─ Apply phases (N-S green at 101, E-W green at 102, etc.)
├─ Advance 1 second
├─ Vehicles move
├─ Check completions:
│  ├─ Vehicle car_42 completed → travel_time = 245s
│  ├─ Vehicle car_43 completed → travel_time = 198s
│  └─ Vehicle bus_12 completed → travel_time = 312s
└─ Update:
   ├─ completed_vehicle_types["car"] += 2
   ├─ completed_vehicle_types["bus"] += 1
   └─ total_travel_time += (245 + 198 + 312) = 755s

State Update:
├─ New vehicle counts: [4, 5, 6, 3, 5, 4, 4, 2]
├─ Queue reward: -(4+5+6+3+5+4+4+2) = -33
└─ New observation: [0.08, 0.10, 0.12, 0.06, ...]

Return to Agent:
{
    "observation": [0.08, 0.10, 0.12, ...],
    "reward": -33,
    "done": False,
    "info": {
        "completed_by_type": {"car": 127, "bus": 15, "motorcycle": 8},
        "step_completed_by_type": {"car": 2, "bus": 1, "motorcycle": 0},
        "total_travel_time": 45985.5,
        "queue_length": 33
    }
}
```

---

## Metrics Computation

### Accumulated Metrics (Over Full Episode)

**During Step Accumulation:**
```python
step_metrics = {
    "step": current_step,
    "reward": step_reward,
    "avg_queue": total_queue / num_intersections,
    "avg_travel_time": total_travel_time / completed_vehicles,
    "completed_vehicles": step_completed_vehicles,
    "throughput": step_completed_vehicles / time_elapsed
}
```

**Episode Summary:**
```python
episode_summary = {
    "episode": episode_num,
    "total_reward": sum_of_rewards,
    "avg_queue": avg_queue_over_episode,
    "avg_travel_time": total_travel_time / total_completed,
    "total_completed": total_completed,
    "completion_rate": total_completed / total_vehicles,
    "by_type": {
        "car": {...},
        "bus": {...},
        "motorcycle": {...}
    }
}
```

---

## Configuration Files

### config.json (Network Topology)

```json
{
    "network": {
        "traffic_light_config": "traffic_lights.add.xml",
        "vehicle_types": "vehicle_types.add.xml",
        "roadnet_file": "roadnet.json",
        "flow_file": "flow.json"
    },
    "simulation": {
        "start_time": 0,
        "end_time": 36000,
        "step_length": 1.0
    },
    "observation": {
        "max_observation_intersections": 8,
        "vehicle_types": ["car", "bus", "motorcycle"]
    },
    "reward": {
        "reward_function": "negative_queue_length",
        "scaling_factor": 1.0
    }
}
```

### roadnet.json (Network Structure)

```json
{
    "intersections": [
        {
            "id": "101",
            "x": 100.0,
            "y": 100.0,
            "width": 40.0,
            "has_traffic_light": true
        },
        ...
    ],
    "roads": [
        {
            "id": "road_101_to_102",
            "from": "101",
            "to": "102",
            "length": 500.0,
            "lanes": 3
        },
        ...
    ]
}
```

---

## Performance Considerations

### Memory Usage
- Per intersection: ~1KB state
- 8 intersections: ~8KB state
- Vehicle tracking: Depends on num_vehicles (typically 100-10000)

### Computation Time
- Per step: ~1-5ms (depends on network size)
- 7200 steps: ~7-36 seconds
- GPU unnecessary for simulation (CPU-bound)

### Scalability
- **Limit:** 8 observable intersections (GAT input size constraint)
- **Workaround:** Train separate agents per region
- **Future:** Implement hierarchical multi-agent control

---

## Common Issues

### Issue 1: Observation Size Mismatch
**Error:** `observation size 28 != expected 32`

**Cause:** Network has fewer than 8 signalized intersections

**Solution:**
```python
# Pad observation with zeros
padded_obs = np.zeros(32)
padded_obs[:obs_size] = observation
```

### Issue 2: Vehicle Type Not Found
**Cause:** Vehicle ID pattern doesn't match known types

**Solution:**
1. Check `vehicle_types.add.xml` for actual ID prefixes
2. Update `_get_vehicle_type()` pattern matching
3. Default to "other" category

### Issue 3: No Completed Vehicles
**Cause:** Simulation too short or vehicles stuck

**Solution:**
- Increase `steps_per_episode`
- Verify routes are valid
- Check traffic light phases enable flow

---

## Integration with Training

### Full Training Loop

```python
from libsignal.world import World
from libsignal.agent import CoLightAgent

world = World("config.json")
agent = CoLightAgent(32, 8, device='cuda')

for episode in range(num_episodes):
    obs, info = world.reset()
    
    for step in range(steps_per_episode):
        # 1. Predict phases
        result = agent.predict_phases(torch.FloatTensor(obs).to('cuda'))
        phases = result["phases"]
        
        # 2. Execute in world
        step_data = world.step(phases)
        
        # 3. Extract metrics
        obs = step_data["observation"]
        reward = step_data["reward"]
        info = step_data["info"]
        
        # 4. Compute loss and train (in actual training)
        # ...
```

---

## Advanced Features

### Custom Reward Functions

```python
def custom_reward(queue, travel_time, throughput):
    """
    Weighted combination of metrics
    """
    return (
        -0.7 * queue +  # Minimize queues (70%)
        -0.2 * travel_time +  # Minimize wait (20%)
        +0.1 * throughput  # Maximize flow (10%)
    )
```

### Vehicle Type-Specific Optimization

```python
def reward_by_type(completed_by_type, target_priority="bus"):
    """
    Boost reward for prioritizing specific vehicle types
    """
    base_reward = -queue_length
    type_bonus = completed_by_type[target_priority] * 10
    return base_reward + type_bonus
```

---

## Summary

The LibSignal backend provides a robust interface to CityFlow, abstracting away simulation details and focusing on RL-relevant information (observation, reward, vehicle tracking). It handles up to 8 intersections simultaneously and tracks vehicles by type for multi-objective optimization.

