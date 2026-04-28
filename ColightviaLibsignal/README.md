# CoLight via LibSignal

Complete Reinforcement Learning Pipeline for Kandevtasthan-Pulchowk Corridor

## Overview

This standalone Streamlit application utilizes the LibSignal library to orchestrate a complete reinforcement learning pipeline for traffic signal control in the Kandevtasthan-Pulchowk corridor.

## Features

### 1. 🔄 Automated Data Conversion Tab (SUMO → CityFlow)
- **Input**: Network.net.xml and calibrated_routes.rou.xml
- **Roadnet Transformation**: Converts SUMO network to roadnet.json with:
  - Non-signalized intersections mapped as 'virtual' nodes
  - Consistent yellow/red timings
- **Flow Transformation**: Converts calibrated routes to flow.json with:
  - SUMO router command for full edge-by-edge paths
  - Vehicles strictly sorted by departure time
- **Calibration Guard**: Automatically disables dynamic routing for simulator parity

### 2. 🧠 CoLight Training Tab (LibSignal Backend)
- **Simulator**: LibSignal World class using CityFlow engine (20x faster training)
- **Agent**: CoLight agent with:
  - 8-head Graph Attentional Network (GAT)
  - 64 hidden dimensions
- **Reward**: Minimum Pressure Reward function (incoming vs. outgoing lane queues)
- **Hardware**: NVIDIA RTX 4050 GPU acceleration via PyTorch

### 3. ✅ Validation & Testing Tab (CityFlow → SUMO)
- **Back-Conversion**: Export optimized signal plans to SUMO format (.add.xml)
- **Multi-Simulator Validation**: Run trained model in SUMO environment for:
  - Realistic vehicle maneuvers (lane changes, U-turns)
  - Pedestrian signals (not supported in CityFlow)
- **Metric Dashboard**: Display Average Travel Time, Queue Length, and Throughput

## Data Integrity & Topology

### Core Intersections
The corridor topology is hardcoded to focus on the 5 core survey intersections:
- Kandevtasthan
- Kesharmahal
- Pulchowk North
- Pulchowk South
- Thapathali

### Vehicle Profiles (Thesis Calibration)
Vehicle profiles in CityFlow roadnet.json match thesis dimensions:
- **Bus**: 12.0m × 2.5m
- **Car**: 4.8m × 1.8m
- **Motorcycle**: 2.1m × 0.8m

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the application:
```bash
streamlit run app.py
```

2. Open your browser to `http://localhost:8501`

3. Follow the workflow:
   - **Tab 1**: Upload SUMO files and convert to CityFlow format
   - **Tab 2**: Train CoLight agent with LibSignal backend
   - **Tab 3**: Validate and export optimized signal plans

## Project Structure

```
ColightviaLibsignal/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── libsignal/            # LibSignal library implementation
│   ├── __init__.py
│   ├── world.py          # CityFlow/SUMO World interface
│   ├── agent.py          # CoLight GAT agent
│   ├── converter.py      # SUMO to CityFlow converter
│   └── metrics.py        # Unified metrics module
└── README.md             # This file
```

## LibSignal API

### World
```python
from libsignal import World

config = {
    "roadnetFile": "roadnet.json",
    "flowFile": "flow.json",
    "end": 3600
}
world = World(config, engine="cityflow")
world.reset()
result = world.step(action)
```

### CoLightAgent
```python
from libsignal import CoLightAgent

agent = CoLightAgent(
    num_intersections=5,
    num_phases=4,
    hidden_dim=64,
    num_heads=8,
    device="cuda"
)
action = agent.select_action(observation, adjacency)
```

### Converter
```python
from libsignal import Converter

converter = Converter(output_dir="cityflow_output")
roadnet_file = converter.convert_network("Network.net.xml")
flow_file = converter.convert_flow("calibrated_routes.rou.xml", "Network.net.xml")
config_file = converter.generate_config(roadnet_file, flow_file)
```

### Metrics
```python
from libsignal import Metrics

metrics = Metrics()
metrics.update(observation, info)
summary = metrics.get_summary()
```

## Hardware Requirements

- **GPU**: NVIDIA RTX 4050 (or compatible CUDA GPU)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 10GB for simulation data

## License

This project is part of the CoLight research initiative for traffic signal optimization using reinforcement learning.
