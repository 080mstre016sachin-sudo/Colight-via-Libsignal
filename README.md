# Signal Optimization via CoLight

End-to-End Reinforcement Learning for Traffic Signal Control integrating video calibration and the CoLight architecture.

## 🚦 Overview

This Streamlit application implements the CoLight (Cooperative Traffic Signal Control) research paper for optimizing traffic signals in the Kandevtasthan-Pulchowk corridor. It integrates your video-calibrated digital twin with advanced Graph Attentional Network (GAT) based reinforcement learning.

## 🧠 Key Features

### Core Architecture
- **CoLight GAT Implementation**: 8-head attention mechanism for intersection coordination
- **Hardware Acceleration**: RTX 4050 GPU optimization with CUDA support
- **Video Data Integration**: Frame-wise processed video output for state initialization
- **Minimum Pressure Reward**: Scientifically accurate reward function from CoLight research

### Multi-Tab Interface
1. **🧠 Model Training**: GAT hyperparameters, reward design, training progress
2. **✅ Model Validation**: Reward curves, queue analysis, travel time comparison
3. **🧪 Model Testing & Synchronization**: Real-time signal coordination, GAT weight visualization
4. **📊 Performance Benchmarking**: Baseline comparison, thesis-ready exports

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- NVIDIA RTX 4050 GPU (recommended)
- CUDA 11.8+ (for GPU acceleration)

### Quick Setup

1. **Clone/Extract to Project Directory**
   ```bash
   cd C:\Users\gupta\SignalOptimizationViaColight
   ```

2. **Run Setup Script**
   ```bash
   python setup.py
   ```

3. **Start Application**
   ```bash
   # Windows
   run.bat
   
   # Linux/Mac
   ./run.sh
   ```

### Manual Setup (Alternative)

1. **Create Virtual Environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate.bat
   
   # Linux/Mac
   source venv/bin/activate
   ```

2. **Install Dependencies**
   ```bash
   # PyTorch with CUDA
   pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118
   
   # Other dependencies
   pip install -r requirements.txt
   ```

3. **Install CityFlow**
   ```bash
   git clone https://github.com/CityFlow/CityFlow.git
   pip install -e CityFlow
   ```

## 📁 Project Structure

```
SignalOptimizationViaColight/
├── app.py                          # Main Streamlit application
├── modules/
│   └── device_manager.py           # GPU detection and management
├── scripts/
│   ├── convert_to_cityflow.py      # SUMO to CityFlow conversion
│   └── adapt_for_colight.py        # CoLight data adaptation
├── requirements.txt                # Python dependencies
├── setup.py                        # Environment setup script
├── run.bat / run.sh               # Application launcher
└── README.md                       # This file
```

## 🚀 Getting Started

### 1. Upload Your Data

In the sidebar, upload the following files:

- **Network File**: `Network.net.xml` (SUMO network configuration)
- **Route File**: `calibrated_routes.rou.xml` (31,963 calibrated vehicles)
- **Video Data**: CSV/Excel with frame-wise vehicle counts
- **Baseline Data**: Current signal timing Excel for comparison

### 2. Train the CoLight Model

Navigate to the **🧠 Model Training** tab:

- Configure GAT hyperparameters (8 heads, 64 hidden dim recommended)
- Select reward function (Minimum Pressure recommended)
- Click "🚀 Start Training"

### 3. Validate Performance

In the **✅ Model Validation** tab:

- Review training reward curves
- Analyze queue length reductions
- Compare travel times against baseline

### 4. Test Synchronization

Use the **🧪 Model Testing & Synchronization** tab to:

- Run simulations with different demand levels
- Visualize real-time signal coordination
- Analyze GAT attention weights between intersections

### 5. Benchmark Results

In the **📊 Performance Benchmarking** tab:

- Compare against uploaded baseline
- View performance improvements
- Export thesis-ready Excel reports

## 🧮 Technical Implementation

### State Space Definition
```
State Vector per Intersection:
- Dimensions 0-11: Lane vehicle counts (max 12 lanes)
- Dimensions 12-15: Current phase (one-hot encoding)
Total: 16 dimensions per intersection
```

### Reward Function
**Minimum Pressure Formula:**
```
r_t^i = -∑_l u_t,l^i
```
Where:
- `r_t^i`: Reward for intersection i at time t
- `u_t,l^i`: Queue length on approaching lane l
- Negative sign: Minimize pressure (incoming - outgoing)

### GAT Architecture
- **Input**: State vectors from all intersections
- **Hidden Dimension**: 64
- **Attention Heads**: 8
- **Output**: Phase logits + value estimates
- **Coordination**: Adjacency matrix for corridor topology

### Corridor Topology
```
Kandevtasthan ←→ Jwagal ←→ Pulchowk
Linear adjacency for green wave coordination
```

## 📊 Performance Metrics

The application tracks:

- **Wait Time Reduction**: % improvement over baseline
- **Queue Dissipation Speed**: Vehicles per minute
- **Throughput**: Total vehicles processed
- **Average Travel Time**: Seconds per vehicle
- **GAT Attention Weights**: Intersection coordination patterns

## 🎓 Thesis Integration

### Export Features
- **Thesis-Format Excel**: Times New Roman, 12pt formatting
- **Performance Summary**: Comprehensive metrics table
- **Synchronization Analysis**: GAT weight visualizations
- **Baseline Comparison**: Scientific validation of RL superiority

### Scientific Rigor
- Uses exact CoLight reward function from research papers
- Implements proper state-reward mapping
- Validates against calibrated 31,963 vehicle scenario
- Provides transparent attention mechanism analysis

## 🔧 Configuration

### GPU Acceleration
The application automatically detects and utilizes the RTX 4050:

```python
# Device detection logic
device, device_name, is_gpu_available = device_manager.detect_and_setup_device()
```

### Hyperparameters
Default training configuration:
- **Learning Rate**: 1e-3
- **Batch Size**: 32
- **Training Episodes**: 1000
- **GAT Heads**: 8
- **Hidden Dimension**: 64

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Not Available**
   - Ensure NVIDIA drivers are updated
   - Verify CUDA 11.8+ installation
   - Check PyTorch CUDA compatibility

2. **CityFlow Installation Failed**
   - Install manually from GitHub repository
   - Ensure C++ compiler is available
   - Check Python version compatibility

3. **Memory Issues**
   - Reduce batch size in training
   - Clear GPU cache between episodes
   - Use CPU fallback if GPU memory insufficient

### Logging
Check the console output for detailed error messages and GPU status information.

## 📚 References

1. **CoLight Paper**: "CoLight: Learning Network-level Cooperation for Traffic Signal Control"
2. **CityFlow**: "CityFlow: A Multi-agent Environment for Large-scale Traffic Signal Control"
3. **GAT Paper**: "Graph Attention Networks"
4. **SUMO**: "Simulation of Urban MObility"

## 🤝 Contributing

This implementation is designed for academic research and thesis validation. For the Kandevtasthan-Pulchowk corridor optimization study.

## 📄 License

This project is for academic research purposes. Please cite the original CoLight and CityFlow papers if used in research.

---

**Developed for**: Signal Optimization via CoLight Research Study  
**Target Corridor**: Kandevtasthan – Pulchowk, Kathmandu  
**Vehicle Volume**: 31,963 calibrated vehicles  
**Hardware**: NVIDIA RTX 4050 GPU acceleration
