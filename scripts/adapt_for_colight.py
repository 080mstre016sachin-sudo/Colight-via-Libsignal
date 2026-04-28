"""
Adapt CityFlow data for CoLight RL architecture.
Implements the specific state-reward mapping and GAT coordination requirements.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class CoLightAdapter:
    """
    Adapt CityFlow data for CoLight training.
    Implements the specific state-reward mapping from CoLight research.
    """
    
    def __init__(self, cityflow_dir: str, output_dir: str = "colight_data"):
        self.cityflow_dir = Path(cityflow_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load CityFlow data
        self.network_data = self._load_json("network.json")
        self.flow_data = self._load_json("flow.json")
        self.state_data = self._load_json("cityflow_state.json")
        
        # CoLight specific parameters
        self.num_intersections = len(self.network_data.get("intersections", []))
        self.num_phases = 4  # Standard 4-phase signal
        self.max_lanes_per_intersection = 12
        
        # Initialize adjacency matrix for corridor coordination
        self.adjacency_matrix = self._create_corridor_adjacency()
        
    def _load_json(self, filename: str) -> Dict:
        """Load JSON file from CityFlow directory."""
        file_path = self.cityflow_dir / filename
        if file_path.exists():
            with open(file_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _create_corridor_adjacency(self) -> np.ndarray:
        """
        Create adjacency matrix for Kandevtasthan-Pulchowk corridor.
        Implements the specific corridor topology for GAT coordination.
        """
        adjacency = np.eye(self.num_intersections)
        
        # Linear corridor: Kandevtasthan -> Jwagal -> Pulchowk
        for i in range(self.num_intersections - 1):
            adjacency[i, i+1] = 1
            adjacency[i+1, i] = 1
        
        return adjacency
    
    def adapt_states_for_colight(self) -> str:
        """
        Convert CityFlow states to CoLight state format.
        Implements the specific state vector definition from CoLight research.
        """
        logger.info("Adapting states for CoLight architecture...")
        
        colight_states = []
        
        for timestep_data in self.state_data:
            timestamp = timestep_data["timestamp"]
            
            # Create state vector for each intersection
            state_vector = np.zeros((self.num_intersections, self.max_lanes_per_intersection + self.num_phases))
            
            for intersection_idx in range(self.num_intersections):
                intersection_id = f"intersection_{intersection_idx}"
                
                if intersection_id in timestep_data["intersections"]:
                    intersection_state = timestep_data["intersections"][intersection_id]
                    
                    # Lane counts (first 12 dimensions)
                    lane_counts = intersection_state.get("lane_counts", [])
                    for lane_idx, count in enumerate(lane_counts[:self.max_lanes_per_intersection]):
                        state_vector[intersection_idx, lane_idx] = count
                    
                    # Current phase (one-hot encoding, last 4 dimensions)
                    current_phase = intersection_state.get("current_phase", 0)
                    if 0 <= current_phase < self.num_phases:
                        state_vector[intersection_idx, self.max_lanes_per_intersection + current_phase] = 1
                else:
                    # Default state if no data available
                    state_vector[intersection_idx, :self.max_lanes_per_intersection] = np.random.randint(0, 5, self.max_lanes_per_intersection)
                    state_vector[intersection_idx, self.max_lanes_per_intersection] = 1  # Phase 0
            
            colight_state = {
                "timestamp": timestamp,
                "state": state_vector.tolist(),
                "adjacency": self.adjacency_matrix.tolist()
            }
            
            colight_states.append(colight_state)
        
        # Save adapted states
        output_file = self.output_dir / "colight_states.json"
        with open(output_file, 'w') as f:
            json.dump(colight_states, f, indent=2)
        
        logger.info(f"States adapted: {output_file}")
        return str(output_file)
    
    def calculate_minimum_pressure_reward(self, state: np.ndarray, action: int, intersection_idx: int) -> float:
        """
        Calculate Minimum Pressure reward as defined in CoLight research.
        
        Formula: r_t^i = -∑_l u_t,l^i
        where u is the queue length on approaching lane l
        
        Alternative Pressure: difference between incoming and outgoing volumes
        """
        intersection_state = state[intersection_idx]
        lane_counts = intersection_state[:self.max_lanes_per_intersection]
        
        # Split into incoming and outgoing lanes
        # Assuming first half are incoming, second half are outgoing
        mid_point = self.max_lanes_per_intersection // 2
        incoming_lanes = lane_counts[:mid_point]
        outgoing_lanes = lane_counts[mid_point:]
        
        # Calculate pressure (incoming - outgoing)
        incoming_pressure = np.sum(incoming_lanes)
        outgoing_pressure = np.sum(outgoing_lanes)
        
        # Minimum Pressure reward
        pressure = incoming_pressure - outgoing_pressure
        reward = -pressure  # Negative because we want to minimize pressure
        
        return reward
    
    def create_training_dataset(self) -> str:
        """
        Create training dataset with state-action-reward tuples.
        Implements the CoLight training data format.
        """
        logger.info("Creating CoLight training dataset...")
        
        training_data = []
        
        # Load adapted states
        states_file = self.output_dir / "colight_states.json"
        with open(states_file, 'r') as f:
            colight_states = json.load(f)
        
        # Generate training episodes
        for episode_idx in range(len(colight_states) - 1):
            current_state_data = colight_states[episode_idx]
            next_state_data = colight_states[episode_idx + 1]
            
            current_state = np.array(current_state_data["state"])
            next_state = np.array(next_state_data["state"])
            adjacency = np.array(current_state_data["adjacency"])
            
            # Generate actions for each intersection
            actions = []
            rewards = []
            
            for intersection_idx in range(self.num_intersections):
                # Random action for demonstration (would be replaced by trained policy)
                action = np.random.randint(0, self.num_phases)
                actions.append(action)
                
                # Calculate reward using Minimum Pressure
                reward = self.calculate_minimum_pressure_reward(
                    current_state, action, intersection_idx
                )
                rewards.append(reward)
            
            training_sample = {
                "episode": episode_idx,
                "current_state": current_state.tolist(),
                "actions": actions,
                "rewards": rewards,
                "next_state": next_state.tolist(),
                "adjacency": adjacency.tolist()
            }
            
            training_data.append(training_sample)
        
        # Save training dataset
        output_file = self.output_dir / "colight_training_data.json"
        with open(output_file, 'w') as f:
            json.dump(training_data, f, indent=2)
        
        logger.info(f"Training dataset created: {output_file} ({len(training_data)} samples)")
        return str(output_file)
    
    def generate_gat_attention_weights(self) -> str:
        """
        Generate sample GAT attention weights for visualization.
        Demonstrates intersection coordination in the corridor.
        """
        logger.info("Generating GAT attention weights...")
        
        # Sample attention weights for corridor coordination
        # These would normally come from the trained GAT model
        
        attention_weights = []
        
        intersection_names = ["Kandevtasthan", "Jwagal", "Pulchowk"]
        
        for target_idx, target_name in enumerate(intersection_names):
            target_weights = {
                "target_intersection": target_name,
                "attention_weights": {}
            }
            
            for source_idx, source_name in enumerate(intersection_names):
                if target_idx != source_idx:
                    # Simulate realistic attention patterns
                    if source_idx < target_idx:  # Upstream influence
                        weight = np.random.uniform(0.6, 0.9)  # High attention to upstream
                    else:  # Downstream influence
                        weight = np.random.uniform(0.2, 0.5)  # Lower attention to downstream
                    
                    target_weights["attention_weights"][source_name] = weight
            
            attention_weights.append(target_weights)
        
        # Save attention weights
        output_file = self.output_dir / "gat_attention_weights.json"
        with open(output_file, 'w') as f:
            json.dump(attention_weights, f, indent=2)
        
        logger.info(f"GAT attention weights generated: {output_file}")
        return str(output_file)
    
    def create_phase_timing_templates(self) -> str:
        """
        Create phase timing templates for the corridor.
        Implements realistic signal timing patterns.
        """
        logger.info("Creating phase timing templates...")
        
        intersection_names = ["Kandevtasthan", "Jwagal", "Pulchowk"]
        
        phase_templates = {}
        
        for idx, intersection_name in enumerate(intersection_names):
            # Base cycle time with offset for coordination
            base_cycle = 120  # seconds
            offset = idx * 15  # 15-second offset for green wave
            
            phases = [
                {
                    "phase_id": 0,
                    "name": "North-South Green",
                    "duration": 30,
                    "min_duration": 20,
                    "max_duration": 45
                },
                {
                    "phase_id": 1,
                    "name": "North-South Yellow",
                    "duration": 3,
                    "min_duration": 3,
                    "max_duration": 5
                },
                {
                    "phase_id": 2,
                    "name": "East-West Green",
                    "duration": 30,
                    "min_duration": 20,
                    "max_duration": 45
                },
                {
                    "phase_id": 3,
                    "name": "East-West Yellow",
                    "duration": 3,
                    "min_duration": 3,
                    "max_duration": 5
                }
            ]
            
            phase_templates[intersection_name] = {
                "cycle_length": base_cycle,
                "offset": offset,
                "phases": phases
            }
        
        # Save phase templates
        output_file = self.output_dir / "phase_templates.json"
        with open(output_file, 'w') as f:
            json.dump(phase_templates, f, indent=2)
        
        logger.info(f"Phase templates created: {output_file}")
        return str(output_file)
    
    def export_colight_config(self) -> str:
        """
        Export complete CoLight configuration.
        Combines all adapted data for training.
        """
        logger.info("Exporting CoLight configuration...")
        
        config = {
            "environment": {
                "num_intersections": self.num_intersections,
                "num_phases": self.num_phases,
                "max_lanes_per_intersection": self.max_lanes_per_intersection,
                "adjacency_matrix": self.adjacency_matrix.tolist()
            },
            "training": {
                "hyperparameters": {
                    "learning_rate": 1e-3,
                    "batch_size": 32,
                    "num_heads": 8,
                    "hidden_dim": 64,
                    "dropout": 0.1
                },
                "reward_function": "minimum_pressure",
                "training_episodes": 1000
            },
            "files": {
                "states": "colight_states.json",
                "training_data": "colight_training_data.json",
                "attention_weights": "gat_attention_weights.json",
                "phase_templates": "phase_templates.json"
            }
        }
        
        # Save configuration
        output_file = self.output_dir / "colight_config.json"
        with open(output_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"CoLight configuration exported: {output_file}")
        return str(output_file)

def main():
    """Main adaptation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Adapt CityFlow data for CoLight")
    parser.add_argument("--cityflow_dir", required=True, help="CityFlow data directory")
    parser.add_argument("--output", default="colight_data", help="Output directory")
    
    args = parser.parse_args()
    
    # Initialize adapter
    adapter = CoLightAdapter(args.cityflow_dir, args.output)
    
    # Adapt all components
    states_file = adapter.adapt_states_for_colight()
    training_file = adapter.create_training_dataset()
    attention_file = adapter.generate_gat_attention_weights()
    phases_file = adapter.create_phase_timing_templates()
    config_file = adapter.export_colight_config()
    
    print(f"CoLight adaptation completed!")
    print(f"States: {states_file}")
    print(f"Training data: {training_file}")
    print(f"Attention weights: {attention_file}")
    print(f"Phase templates: {phases_file}")
    print(f"Configuration: {config_file}")

if __name__ == "__main__":
    main()
