# Complete Documentation Index

Welcome to the Signal Optimization via CoLight documentation. This index helps you find the right resource for your needs.

---

## 📚 Documentation Files

### 1. **PROJECT_OVERVIEW.md**
**Start here for a complete introduction**
- Executive summary and key capabilities
- Project structure and components
- Core architecture overview
- Getting started instructions
- Dependencies and technical innovations

**Use when:**
- You're new to the project
- Need a high-level understanding
- Want to understand system components

**Key sections:**
- Component overview (CoLight Agent, LibSignal World, Metrics)
- Training architecture
- Streamlit interface tabs
- Performance metrics

---

### 2. **COLIGHT_AGENT.md**
**Deep dive into the Graph Attention Network agent**
- Architecture and GAT layer details
- Multi-head attention mechanism
- Phase prediction algorithm
- Attention export for visualization
- Training loop integration

**Use when:**
- Building or modifying the agent
- Understanding attention mechanisms
- Debugging training issues
- Implementing custom reward functions

**Key sections:**
- GAT layer internals
- Forward vs predict_phases methods
- Attention visualization format
- Post-training inference process

---

### 3. **LIBSIGNAL_BACKEND.md**
**Complete guide to the CityFlow simulator interface**
- Vehicle tracking and classification
- Observation generation pipeline
- Reward computation
- Phase control mechanism
- Configuration and file formats

**Use when:**
- Modifying simulation behavior
- Understanding vehicle tracking
- Debugging observation issues
- Working with different road networks

**Key sections:**
- System architecture
- Vehicle type classification
- Observation normalization
- Metrics computation
- Integration with training

---

### 4. **STREAMLIT_APP.md**
**User interface guide and workflow instructions**
- Installation and launch
- Tab-by-tab feature guide
- Configuration parameters
- Data management and uploads
- Real-time optimization workflow

**Use when:**
- Using the Streamlit interface
- Configuring training parameters
- Managing datasets
- Analyzing results

**Key sections:**
- Tab features (Data Conversion, Training, Post-Processing, etc.)
- Hyperparameter tuning guide
- Real-time optimization workflow
- Keyboard shortcuts and file management

---

### 5. **API_REFERENCE.md**
**Complete API documentation for all modules**
- CoLightAgent class and methods
- World class and methods
- TrafficMetrics class
- SUMOToCityFlowConverter class
- Data format specifications
- Error codes and benchmarks

**Use when:**
- Calling API functions from code
- Understanding function signatures
- Writing custom scripts
- Integrating with other systems

**Key sections:**
- Class/method signatures with parameters
- Return value specifications
- Data format examples (JSON, CSV)
- Performance benchmarks

---

### 6. **TRAINING_GUIDE.md**
**Comprehensive training manual**
- Quick start (5 minutes)
- Training phases explained
- Hyperparameter tuning guide
- Common training scenarios
- Training monitoring and resumption
- Performance optimization tips

**Use when:**
- Running training for first time
- Tuning hyperparameters
- Understanding training process
- Optimizing for speed or quality

**Key sections:**
- Training architecture and phases
- Parameter effects and tuning strategies
- Scenario-specific configurations (quick test, production)
- Troubleshooting training issues

---

### 7. **TROUBLESHOOTING.md**
**Problem diagnosis and solutions**
- Quick diagnosis guide
- Training issues and fixes
- Dataset and file problems
- Configuration validation
- Error message reference
- Performance optimization checklist

**Use when:**
- App won't start
- Training crashes
- Getting unexpected results
- Need performance improvement

**Key sections:**
- Quick diagnosis procedures
- Root cause analysis for common issues
- Step-by-step solutions
- Error code reference table

---

## 🚀 Quick Navigation by Use Case

### I want to get started quickly
1. Read: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) - "Getting Started" section
2. Read: [STREAMLIT_APP.md](STREAMLIT_APP.md) - "Tab 3: CoLight Training"
3. Follow: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) - "Quick Start" section

### I'm running training and want to tune hyperparameters
1. Read: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) - "Hyperparameter Tuning Guide"
2. Reference: [STREAMLIT_APP.md](STREAMLIT_APP.md) - "Hyperparameter Tuning Guide"
3. Check: [TROUBLESHOOTING.md](TROUBLESHOOTING.md) if issues arise

### I want to understand how the model works
1. Read: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) - "Core Components"
2. Deep dive: [COLIGHT_AGENT.md](COLIGHT_AGENT.md) - Complete architecture
3. Reference: [API_REFERENCE.md](API_REFERENCE.md) - Method signatures

### I'm having issues or errors
1. Check: [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - Find your error
2. Follow: Step-by-step solution
3. Reference: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) or [STREAMLIT_APP.md](STREAMLIT_APP.md) if needed

### I want to integrate with my own code
1. Reference: [API_REFERENCE.md](API_REFERENCE.md) - All function signatures
2. Example: [LIBSIGNAL_BACKEND.md](LIBSIGNAL_BACKEND.md) - Integration examples
3. Deep dive: Individual module markdown files for details

### I want to modify the simulator or agent
1. Read: [LIBSIGNAL_BACKEND.md](LIBSIGNAL_BACKEND.md) - Simulator interface
2. Read: [COLIGHT_AGENT.md](COLIGHT_AGENT.md) - Agent implementation
3. Reference: [API_REFERENCE.md](API_REFERENCE.md) - Method signatures

### I want to deploy the trained model
1. Read: [STREAMLIT_APP.md](STREAMLIT_APP.md) - "Tab 5: Real-Time Optimization"
2. Reference: [COLIGHT_AGENT.md](COLIGHT_AGENT.md) - "predict_phases" method
3. Check: [API_REFERENCE.md](API_REFERENCE.md) - Output format specifications

---

## 📖 Documentation Structure

```
Documentation Files (Markdown Format)
│
├─ PROJECT_OVERVIEW.md
│  └─ High-level introduction to entire system
│
├─ COLIGHT_AGENT.md
│  └─ Deep dive into GAT neural network
│
├─ LIBSIGNAL_BACKEND.md
│  └─ CityFlow simulator interface
│
├─ STREAMLIT_APP.md
│  └─ User interface guide
│
├─ API_REFERENCE.md
│  └─ Complete API documentation
│
├─ TRAINING_GUIDE.md
│  └─ Training procedures and tuning
│
├─ TROUBLESHOOTING.md
│  └─ Problem diagnosis and solutions
│
└─ DOCUMENTATION_INDEX.md (this file)
   └─ Navigation guide
```

---

## 🎯 Key Concepts Reference

### Architecture
- **GAT (Graph Attention Network):** Neural network with attention mechanism
  - Reference: [COLIGHT_AGENT.md](COLIGHT_AGENT.md)
- **LibSignal Backend:** CityFlow simulator wrapper
  - Reference: [LIBSIGNAL_BACKEND.md](LIBSIGNAL_BACKEND.md)

### Training
- **Episode:** Full simulation run with reset
- **Step:** One-second time increment in simulator
- **Checkpoint:** Saved model weights at interval
  - Reference: [TRAINING_GUIDE.md](TRAINING_GUIDE.md)

### Metrics
- **Reward:** -1 × queue length (objective function)
- **GEH:** Goodness-of-fit statistic (validation)
- **Travel Time:** Vehicle time from entry to exit
  - Reference: [LIBSIGNAL_BACKEND.md](LIBSIGNAL_BACKEND.md)

### Files
- **roadnet.json:** Road network topology
- **flow.json:** Vehicle routes and flow
- **training_config.json:** Run configuration snapshot
  - Reference: [API_REFERENCE.md](API_REFERENCE.md)

---

## 💡 Common Workflows

### Workflow 1: Quick Test (10 min)
```
1. Launch app (streamlit run app.py)
2. Leave default settings
3. Click "Start Training"
4. Monitor progress
5. Review generated metrics
```
Resources: [STREAMLIT_APP.md](STREAMLIT_APP.md), [TRAINING_GUIDE.md](TRAINING_GUIDE.md)

### Workflow 2: Production Training (2-4 hours)
```
1. Upload custom dataset (Tab 1)
2. Configure training parameters (Tab 3)
3. Start training
4. Monitor checkpoints
5. Review final analysis (Tab 2)
6. Download results
```
Resources: [STREAMLIT_APP.md](STREAMLIT_APP.md), [TRAINING_GUIDE.md](TRAINING_GUIDE.md)

### Workflow 3: Real-Time Prediction
```
1. Load trained model
2. Upload live vehicle counts
3. Get phase predictions
4. Feed to signal controllers
```
Resources: [STREAMLIT_APP.md](STREAMLIT_APP.md) Tab 5, [API_REFERENCE.md](API_REFERENCE.md)

---

## 🔍 Finding Specific Information

### Training Parameters
- What to set → [STREAMLIT_APP.md](STREAMLIT_APP.md) Configuration section
- How they work → [TRAINING_GUIDE.md](TRAINING_GUIDE.md) Hyperparameter Tuning
- Ranges/defaults → [API_REFERENCE.md](API_REFERENCE.md) TrainingConfig

### Model Architecture
- Overview → [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) Core Components
- Details → [COLIGHT_AGENT.md](COLIGHT_AGENT.md) Architecture
- Code API → [API_REFERENCE.md](API_REFERENCE.md) CoLightAgent class

### Simulator Behavior
- Overview → [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)
- Details → [LIBSIGNAL_BACKEND.md](LIBSIGNAL_BACKEND.md)
- Code API → [API_REFERENCE.md](API_REFERENCE.md) World class

### Metrics & Analysis
- Overview → [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) Performance Metrics
- Charts → [STREAMLIT_APP.md](STREAMLIT_APP.md) Tab 2 Post-Processing
- Computation → [LIBSIGNAL_BACKEND.md](LIBSIGNAL_BACKEND.md) Metrics Computation

---

## ⚡ Performance Tips

**For Speed:**
- Reference: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) Performance Tuning
- Checklist: [TROUBLESHOOTING.md](TROUBLESHOOTING.md) Optimization Checklist

**For Quality:**
- Reference: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) Scenario 3: Production
- Tuning: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) Hyperparameter Tuning

---

## 📞 Support Resources

### Before Reporting Issues
1. Check: [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - Error reference
2. Try: Suggested solutions from [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
3. Collect: Debug information from [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

### When Seeking Help
- Provide: System info (Python, PyTorch version, GPU info)
- Include: Full error traceback from terminal
- Attach: training_config.json from failed run
- Reference: Which documentation file you were following

---

## 📋 Markdown File Sizes & Reading Time

| File | Size | Read Time |
|------|------|-----------|
| PROJECT_OVERVIEW.md | ~15KB | 20 min |
| COLIGHT_AGENT.md | ~18KB | 25 min |
| LIBSIGNAL_BACKEND.md | ~20KB | 30 min |
| STREAMLIT_APP.md | ~22KB | 30 min |
| API_REFERENCE.md | ~18KB | 25 min |
| TRAINING_GUIDE.md | ~24KB | 35 min |
| TROUBLESHOOTING.md | ~18KB | 25 min |
| **Total** | **~135KB** | **~3 hours** |

---

## ✅ Documentation Checklist

- [x] Project overview with capabilities
- [x] CoLight agent architecture and API
- [x] LibSignal backend interface
- [x] Streamlit UI guide
- [x] Complete API reference
- [x] Training procedures and tuning
- [x] Troubleshooting and diagnostics
- [x] Real-time optimization guide
- [x] Code examples and workflows
- [x] Performance benchmarks
- [x] Error codes and solutions

---

## 🔄 Documentation Updates

All documentation is current as of **April 28, 2026** and matches:
- App version: Latest Streamlit 1.28+
- PyTorch version: 2.0+
- Training episodes limit: **1-2000** (recently updated)
- Max observable intersections: **8**
- Default GAT heads: **8**
- Default hidden dimension: **64**

---

## 🎓 Learning Path

### Beginner Path (2-3 hours)
1. Read: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) (20 min)
2. Follow: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) Quick Start (5 min)
3. Use: [STREAMLIT_APP.md](STREAMLIT_APP.md) - Run quick test (10 min)
4. Troubleshoot: [TROUBLESHOOTING.md](TROUBLESHOOTING.md) if needed (10 min)

### Intermediate Path (4-6 hours)
1. Beginner path above
2. Read: [COLIGHT_AGENT.md](COLIGHT_AGENT.md) (25 min)
3. Read: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) full (35 min)
4. Tune: Follow hyperparameter scenarios (30 min)
5. Reference: [API_REFERENCE.md](API_REFERENCE.md) as needed

### Advanced Path (8-10 hours)
1. Intermediate path above
2. Read: All documentation thoroughly
3. Study: [LIBSIGNAL_BACKEND.md](LIBSIGNAL_BACKEND.md) (30 min)
4. Implement: Custom reward functions or modifications
5. Deploy: Set up real-time prediction (Tab 5)

---

## 📢 Quick Links

**Start Here:**
- [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) - Getting Started section

**Common Tasks:**
- Run training: [STREAMLIT_APP.md](STREAMLIT_APP.md) → [TRAINING_GUIDE.md](TRAINING_GUIDE.md)
- Tune parameters: [TRAINING_GUIDE.md](TRAINING_GUIDE.md) Hyperparameter Tuning
- Debug issues: [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- Understand API: [API_REFERENCE.md](API_REFERENCE.md)
- Deploy model: [STREAMLIT_APP.md](STREAMLIT_APP.md) Tab 5

---

## ✨ Summary

This documentation provides comprehensive coverage of the Signal Optimization via CoLight project across 7 markdown files:

- **3-hour overview** → Start with PROJECT_OVERVIEW.md
- **Complete API reference** → Use API_REFERENCE.md
- **Training manual** → Follow TRAINING_GUIDE.md
- **Problem solving** → Consult TROUBLESHOOTING.md
- **Deep technical dives** → Read COLIGHT_AGENT.md, LIBSIGNAL_BACKEND.md

All files are optimized for NotebookLM upload (markdown format) and provide production-ready guidance.

