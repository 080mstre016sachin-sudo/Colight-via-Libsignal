"""
CityFlow Simulator Interface for Streamlit Integration
Provides real-time simulation visualization for CityFlow digital twin
"""

import streamlit as st
import json
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional

class StreamlitSimulatorInterface:
    """
    Interface for CityFlow simulator integration with Streamlit
    """
    
    def __init__(self):
        self.simulation_data = {}
        self.is_running = False
        self.current_step = 0
        self.simulator = None
        self.engine_initialized = False
        self.simulation_state = {}  # Persistent buffer for RL data like GAT weights
    
    def start_simulation_engine(self, config_file="frontend/data/config.json"):
        """Initialize CityFlow engine with config file"""
        try:
            # Import CityFlow engine (mock implementation for now)
            import cityflow.engine as engine
            
            # Initialize engine with config
            eng = engine.Engine(config_file)
            self.simulator = eng
            self.engine_initialized = True
            
            # Initialize simulation state with default values
            self.simulation_state = {
                "current_step": 0,
                "total_steps": 3600,
                "gat_weights": [],
                "intersection_efficiency": 0.0,
                "gat_coordination_score": 0.0,
                "active_vehicles": 0,
                "avg_speed": 0.0,
                "queue_length": 0.0,
                "throughput": 0.0
            }
            
            print(f"CityFlow engine initialized with config: {config_file}")
            return True
            
        except Exception as e:
            print(f"Error initializing CityFlow engine: {e}")
            self.engine_initialized = False
            return False
    
    def start(self, config_file="frontend/data/config.json"):
        """Robust start method with CityFlow engine initialization"""
        if not self.engine_initialized:
            success = self.start_simulation_engine(config_file)
            if success:
                self.is_running = True
                return True
            else:
                return False
        else:
            self.is_running = True
            return True
    
    def get_intersection_status(self, intersection_id):
        """Get status for specific intersection using corridor topology"""
        if not self.engine_initialized or not self.simulator:
            return {
                "id": intersection_id,
                "status": "not_initialized",
                "vehicles": 0,
                "queue_length": 0,
                "signal_phase": 0
            }
        
        try:
            # Get intersection status from CityFlow engine
            status = self.simulator.get_intersection(intersection_id)
            
            # Ensure status has required fields
            return {
                "id": intersection_id,
                "status": "active",
                "vehicles": status.get("vehicle_count", 0),
                "queue_length": status.get("queue_length", 0),
                "signal_phase": status.get("current_phase", 0),
                "avg_speed": status.get("avg_speed", 0.0)
            }
            
        except Exception as e:
            print(f"Error getting intersection status for {intersection_id}: {e}")
            return {
                "id": intersection_id,
                "status": "error",
                "vehicles": 0,
                "queue_length": 0,
                "signal_phase": 0,
                "avg_speed": 0.0
            }
    
    def reset_simulation(self):
        """Reset simulation state"""
        self.is_running = False
        self.current_step = 0
        
        if self.engine_initialized and self.simulator:
            try:
                self.simulator.reset()
                print("Simulation reset successfully")
            except Exception as e:
                print(f"Error resetting simulation: {e}")
        
        print("Simulation state reset")
        
    def load_simulation_data(self):
        """Load simulation data from files"""
        try:
            # Load configuration
            config_path = Path("frontend/data/config.json")
            if config_path.exists():
                with open(config_path, 'r') as f:
                    config = json.load(f)
                    self.simulation_data["config"] = config
                    print(f"Loaded config: {config.get('simulation', {}).get('total_steps', 0)} steps")
            
            # Load roadnet
            roadnet_path = Path("frontend/data/roadnet_log.json")
            if roadnet_path.exists():
                with open(roadnet_path, 'r') as f:
                    roadnet = json.load(f)
                    self.simulation_data["roadnet"] = roadnet
                    print(f"Loaded roadnet: {len(roadnet.get('intersections', []))} intersections")
            
            # Load replay data
            replay_path = Path("frontend/data/baseline_replay.json")
            if replay_path.exists():
                with open(replay_path, 'r') as f:
                    replay = json.load(f)
                    self.simulation_data["replay"] = replay
                    print(f"Loaded replay: {len(replay.get('steps', []))} steps")
            
            # Load GAT attention data
            gat_path = Path("frontend/data/gat_attention.json")
            if gat_path.exists():
                with open(gat_path, 'r') as f:
                    gat = json.load(f)
                    self.simulation_data["gat"] = gat
                    print(f"Loaded GAT attention: {len(gat.get('attention_weights', []))} entries")
            
            return True
            
        except Exception as e:
            print(f"Error loading simulation data: {e}")
            return False
    
    def start_simulation(self):
        """Starts simulation"""
        self.is_running = True
        print("Simulation started")
    
    def stop_simulation(self):
        """Stops simulation"""
        self.is_running = False
        print("Simulation stopped")
    
    def update_simulation(self, step_data):
        """Updates simulation state"""
        self.current_step = step_data.get("step", self.current_step)
        print(f"Simulation updated to step {self.current_step}")
    
    def get_simulator_url(self):
        """Get URL for the standalone HTML simulator"""
        # Check if HTTP server is running and return appropriate URL
        return "http://localhost:8080/frontend/index.html"
    
    def get_simulator_status(self):
        """Get current simulator status"""
        return {
            "running": self.is_running,
            "current_step": self.current_step,
            "total_steps": len(self.simulation_data.get("replay", {}).get("steps", [])),
            "has_data": bool(self.simulation_data)
        }
    
    def get_streamlit_metrics(self):
        """Get metrics for Streamlit display"""
        replay_data = self.simulation_data.get("replay", {})
        steps = replay_data.get("steps", [])
        gat_data = self.simulation_data.get("gat", {})
        
        if not steps:
            return {
                "active_vehicles": 0,
                "avg_speed": 0.0,
                "queue_length": 0,
                "throughput": 0.0,
                "simulation_steps": 0,
                "intersections": len(self.simulation_data.get("roadnet", {}).get("intersections", [])),
                "gat_attention": len(gat_data.get("attention_weights", [])),
                "signal_efficiency": 0.0,
                "intersection_efficiency": 0.0,
                "gat_coordination_score": 0.0
            }
        
        # Calculate basic metrics from simulation data
        total_vehicles = max([step.get("active_vehicles", 0) for step in steps]) if steps else 0
        avg_speeds = [step.get("avg_speed", 0) for step in steps]
        avg_speed = sum(avg_speeds) / len(avg_speeds) if avg_speeds else 0.0
        total_queues = [sum(step.get("queue_lengths", [0])) for step in steps]
        avg_queue = sum(total_queues) / len(total_queues) if total_queues else 0.0
        
        # Calculate throughput and basic efficiency
        avg_throughput = total_vehicles / len(steps) if steps else 0.0
        signal_efficiency = max(0, min(100, (avg_speed / 30) * 100))  # Assuming 30 km/h as optimal
        
        # Calculate intersection efficiency: ratio of Total Throughput to Average Lane Pressure
        # Lane pressure is approximated by queue length (lower = better)
        min_queue_pressure = min([sum(step.get("queue_lengths", [0])) for step in steps]) if steps else 1
        max_throughput = max([step.get("active_vehicles", 0) for step in steps]) if steps else 1
        intersection_efficiency = (max_throughput / max(min_queue_pressure, 1)) * 100  # Scale to percentage
        
        # Calculate GAT coordination score from 8-head attention weights
        gat_coordination_score = self._calculate_gat_coordination_score(gat_data)
        
        return {
            "active_vehicles": total_vehicles,
            "avg_speed": round(avg_speed, 2),
            "queue_length": round(avg_queue, 2),
            "throughput": round(avg_throughput, 2),
            "simulation_steps": len(steps),
            "intersections": len(self.simulation_data.get("roadnet", {}).get("intersections", [])),
            "gat_attention": len(gat_data.get("attention_weights", [])),
            "signal_efficiency": round(signal_efficiency, 2),
            "intersection_efficiency": round(intersection_efficiency, 2),
            "gat_coordination_score": round(gat_coordination_score, 3)
        }
    
    def _calculate_gat_coordination_score(self, gat_data):
        """Calculate GAT coordination score from 8-head attention weights"""
        if not gat_data or not gat_data.get("attention_weights"):
            return 0.0
        
        attention_weights = gat_data["attention_weights"]
        
        # Core intersections for coordination analysis
        core_intersections = [
            "Kandevtasthan", "Kesharmahal", "Pulchowk_North", 
            "Pulchowk_South", "Thapathali"
        ]
        
        total_coordination = 0.0
        coordination_count = 0
        
        # Process 8 attention heads
        for head_idx in range(8):  # 8-head GAT architecture
            if head_idx < len(attention_weights):
                head_weights = attention_weights[head_idx]
                
                # Calculate coordination between core intersections
                for i, from_intersection in enumerate(core_intersections):
                    for j, to_intersection in enumerate(core_intersections):
                        if i != j and i < len(head_weights) and j < len(head_weights[i]):
                            # Get attention weight between intersections
                            attention_value = head_weights[i][j] if isinstance(head_weights[i], list) else 0.0
                            
                            if attention_value > 0:
                                total_coordination += attention_value
                                coordination_count += 1
        
        # Calculate average coordination score
        if coordination_count > 0:
            coordination_score = total_coordination / coordination_count
        else:
            coordination_score = 0.0
        
        # Normalize to 0-1 scale (higher = better coordination)
        normalized_score = min(1.0, coordination_score)
        
        return normalized_score
    
    def export_config_json(self, output_path="frontend/data/config.json"):
        """Export configuration data to config.json file"""
        try:
            # Create default configuration if not loaded
            if not self.simulation_data.get("config"):
                config = {
                    "simulation": {
                        "total_steps": 3600,
                        "peak_hour_start": 32400,
                        "peak_hour_end": 36000,
                        "time_window": {
                            "start": "09:00",
                            "end": "10:00",
                            "description": "Peak hour traffic analysis"
                        }
                    },
                    "intersections": {
                        "count": 5,
                        "names": [
                            "Kandevtasthan",
                            "Kesharmahal",
                            "Pulchowk_North",
                            "Pulchowk_South",
                            "Thapathali"
                        ],
                        "phases": 4,
                        "lanes_per_intersection": 12
                    },
                    "gat_model": {
                        "num_heads": 8,
                        "hidden_dim": 64,
                        "attention_layers": 1
                    },
                    "data_files": {
                        "roadnet": "roadnet_log.json",
                        "baseline_replay": "baseline_replay.json",
                        "gat_replay": "gat_replay.json",
                        "gat_attention": "gat_attention.json"
                    },
                    "visualization": {
                        "vehicle_colors": {
                            "car": "#4CAF50",
                            "bus": "#FF9800",
                            "motorcycle": "#2196F3",
                            "truck": "#9C27B0"
                        },
                        "phase_colors": [
                            "#4CAF50",
                            "#FFEB3B",
                            "#F44336",
                            "#FFEB3B"
                        ],
                        "attention_colors": {
                            "high": "#ff4444",
                            "medium": "#ffaa00",
                            "low": "#44ff44"
                        }
                    }
                }
            else:
                config = self.simulation_data["config"]
            
            # Ensure directory exists
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Write config to file
            with open(output_path, 'w') as f:
                json.dump(config, f, indent=2)
            
            print(f"Config exported to {output_path}")
            return True
            
        except Exception as e:
            print(f"Error exporting config: {e}")
            return False

# Global instance
simulator_interface = StreamlitSimulatorInterface()

def render_simulator_tab():
    """Render the CityFlow simulator tab in Streamlit"""
    st.header("🌐 CityFlow Real-Time Simulator")
    
    # Initialize simulator interface
    if not hasattr(st.session_state, 'simulator_initialized'):
        st.session_state.simulator_initialized = True
        
        # Load simulation data
    if simulator_interface.load_simulation_data():
        st.success("✅ Simulation data loaded successfully!")
        st.session_state.simulation_data = simulator_interface.simulation_data
    else:
        st.error("❌ Failed to load simulation data")
        st.stop()
        return
    
    # Simulation controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("▶ Start", type="primary"):
            if not simulator_interface.engine_initialized:
                # Initialize CityFlow engine first
                if simulator_interface.start_simulation_engine():
                    st.session_state.simulator_initialized = True
                    st.session_state.simulator = simulator_interface  # Store in session state
                    simulator_interface.start_simulation()
                    st.success("✅ CityFlow engine started successfully!")
                else:
                    st.error("❌ Failed to initialize CityFlow engine")
            else:
                simulator_interface.start_simulation()
                st.session_state.simulator = simulator_interface  # Ensure session state persistence
    
    with col2:
        if st.button("⏹ Stop", type="secondary"):
            simulator_interface.stop_simulation()
    
    with col3:
        if st.button("🔄 Reset"):
            simulator_interface.reset_simulation()
            st.rerun()
    
    # Simulation status
    st.subheader("📊 Simulation Status")
    
    if st.session_state.get('simulator_data'):
        config = st.session_state.simulation_data.get('config', {})
        replay = st.session_state.simulation_data.get('replay', {})
        gat = st.session_state.simulation_data.get('gat', {})
        
        st.write(f"**Configuration:** {config.get('simulation', {}).get('total_steps', 0)} steps")
        st.write(f"**Roadnet:** {len(st.session_state.simulation_data.get('roadnet', {}).get('intersections', []))} intersections")
        st.write(f"**Replay Data:** {len(replay.get('steps', []))} steps")
        st.write(f"**GAT Data:** {len(gat.get('attention_weights', []))} attention entries")
        
        # Current state
        st.write(f"**Current Step:** {simulator_interface.current_step}")
        st.write(f"**Status:** {'Running' if simulator_interface.is_running else 'Stopped'}")

def main():
    """Main function for Streamlit app"""
    render_simulator_tab()

if __name__ == "__main__":
    main()
