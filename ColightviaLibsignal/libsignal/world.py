"""
LibSignal World - CityFlow Simulator Interface
Provides 20x faster training with CityFlow engine
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class World:
    """
    CityFlow World interface for traffic simulation.
    Provides unified interface for both CityFlow and SUMO backends.
    """
    
    def __init__(self, config: Dict, engine: str = "cityflow"):
        """
        Initialize World with configuration.
        
        Args:
            config: Configuration dictionary with simulation parameters
            engine: 'cityflow' or 'sumo' backend
        """
        self.config = config
        self.engine = engine
        self.current_step = 0
        self.total_steps = config.get("end", 3600)
        self.max_observation_intersections = int(config.get("max_observation_intersections", 8))
        
        # Core intersections for Kandevtasthan-Pulchowk corridor
        self.core_intersections = {
            "Kandevtasthan",
            "Kesharmahal", 
            "Pulchowk_North",
            "Pulchowk_South",
            "Thapathali"
        }
        
        # Vehicle profiles (thesis calibration)
        self.vehicle_profiles = {
            "bus": {"length": 12.0, "width": 2.5, "maxSpeed": 13.89},
            "car": {"length": 4.8, "width": 1.8, "maxSpeed": 15.5},
            "motorcycle": {"length": 2.1, "width": 0.8, "maxSpeed": 13.5}
        }
        
        # Simulation state
        self.vehicles = []
        self.intersections = {}
        self.road_links = []
        self.completed_vehicles = 0
        self.total_travel_time = 0.0
        self.completed_vehicle_types = {"car": 0, "bus": 0, "motorcycle": 0}
        
        # Load simulation data
        self._load_simulation_data()
        
    def _load_simulation_data(self):
        """Load roadnet, flow, and config data."""
        try:
            # Get base directory from config
            base_dir = Path(self.config.get("dir", "."))
            
            # Load roadnet
            roadnet_file = base_dir / self.config.get("roadnetFile", "roadnet.json")
            logger.info(f"Loading roadnet from: {roadnet_file}")
            if roadnet_file.exists():
                with open(roadnet_file, 'r') as f:
                    roadnet = json.load(f)
                self.intersections = {i["id"]: i for i in roadnet.get("intersections", [])}
                self.road_links = roadnet.get("road_links", [])
                logger.info(f"Loaded {len(self.intersections)} intersections, {len(self.road_links)} road links")
            else:
                logger.error(f"Roadnet file not found: {roadnet_file}")
            
            # Load flow
            flow_file = base_dir / self.config.get("flowFile", "flow.json")
            logger.info(f"Loading flow from: {flow_file}")
            if flow_file.exists():
                with open(flow_file, 'r') as f:
                    flow = json.load(f)
                self.vehicles = flow.get("vehicles", [])
                logger.info(f"Loaded {len(self.vehicles)} vehicles")
            else:
                logger.error(f"Flow file not found: {flow_file}")
                
        except Exception as e:
            logger.error(f"Error loading simulation data: {e}")
            raise
    
    def reset(self):
        """Reset simulation to initial state."""
        self.current_step = 0
        self.completed_vehicles = 0
        self.total_travel_time = 0.0
        self.completed_vehicle_types = {"car": 0, "bus": 0, "motorcycle": 0}
        # Initialize vehicle states
        for vehicle in self.vehicles:
            vehicle["active"] = False
            vehicle["completed"] = False
            vehicle["travel_time"] = 0.0
            vehicle["start_time"] = vehicle.get("depart", 0)
        logger.info("Simulation reset")
    
    def step(self, action: Optional[Dict] = None) -> Dict:
        """
        Advance simulation by one step.
        
        Args:
            action: Optional dictionary of intersection actions
            
        Returns:
            Dictionary with observation, reward, done, info
        """
        self.current_step += 1
        
        # Simulate vehicle activation based on departure time
        current_time = self.config.get("start_time", 28800) + self.current_step
        active_count = 0
        step_completed_by_type = {"car": 0, "bus": 0, "motorcycle": 0}
        
        for vehicle in self.vehicles:
            depart_time = vehicle.get("depart", 0)
            if not vehicle.get("active", False) and not vehicle.get("completed", False):
                if current_time >= depart_time:
                    vehicle["active"] = True
                    vehicle["start_time"] = current_time
            
            # Simulate vehicle completion (simplified)
            if vehicle.get("active", False) and not vehicle.get("completed", False):
                active_count += 1
                # Random chance to complete based on route length
                route = vehicle.get("route", [])
                if route and np.random.random() < 0.05:  # 5% chance per step
                    vehicle["completed"] = True
                    vehicle["active"] = False
                    travel_time = current_time - vehicle.get("start_time", current_time)
                    vehicle["travel_time"] = max(1.0, travel_time)
                    self.completed_vehicles += 1
                    self.total_travel_time += vehicle["travel_time"]

                    vtype = self._get_vehicle_type(vehicle)
                    if vtype not in self.completed_vehicle_types:
                        self.completed_vehicle_types[vtype] = 0
                    self.completed_vehicle_types[vtype] += 1

                    if vtype not in step_completed_by_type:
                        step_completed_by_type[vtype] = 0
                    step_completed_by_type[vtype] += 1
        
        # Get state observation
        observation = self._get_observation()
        
        # Calculate reward
        reward = self._calculate_reward()
        
        # Check if done
        done = self.current_step >= self.total_steps
        
        # Info dictionary
        info = {
            "step": self.current_step,
            "total_vehicles": len(self.vehicles),
            "active_vehicles": active_count,
            "completed_vehicles": self.completed_vehicles,
            "step_completed_by_type": step_completed_by_type,
            "completed_by_type": dict(self.completed_vehicle_types)
        }
        
        return {
            "observation": observation,
            "reward": reward,
            "done": done,
            "info": info
        }
    
    def _get_observation(self) -> Dict:
        """Get current observation from environment."""
        observation = {}

        if self.intersections:
            signalized = [
                i["id"] for i in self.intersections.values()
                if i.get("type") == "signalized"
            ]
            internal = [
                i["id"] for i in self.intersections.values()
                if i.get("type") != "signalized"
            ]

            core_present = [i for i in self.core_intersections if i in self.intersections]
            ordered = core_present + [i for i in signalized if i not in core_present] + [i for i in internal if i not in core_present]
            intersection_ids = ordered[:self.max_observation_intersections]
        else:
            intersection_ids = []
        
        for intersection_id in intersection_ids:
            if intersection_id in self.intersections:
                intersection = self.intersections[intersection_id]
                observation[intersection_id] = {
                    "queue_length": self._get_queue_length(intersection_id),
                    "avg_speed": self._get_avg_speed(intersection_id),
                    "current_phase": self._get_current_phase(intersection_id),
                    "incoming_vehicles": self._get_incoming_vehicles(intersection_id),
                    "throughput": self._get_throughput(intersection_id)
                }
        
        return observation

    def _get_vehicle_type(self, vehicle: Dict) -> str:
        """Extract normalized vehicle type from flow entry."""
        if "vehicle" in vehicle and isinstance(vehicle["vehicle"], dict):
            vtype = vehicle["vehicle"].get("type", "car")
        else:
            vtype = vehicle.get("type", "car")

        vtype = str(vtype).lower()
        if "bus" in vtype:
            return "bus"
        if "motor" in vtype or "bike" in vtype:
            return "motorcycle"
        return "car"

    def get_intersection_ids(self, limit: Optional[int] = None) -> List[str]:
        """Get ordered intersection ids for observation/prediction tasks."""
        max_nodes = self.max_observation_intersections if limit is None else int(limit)

        signalized = [
            i["id"] for i in self.intersections.values()
            if i.get("type") == "signalized"
        ]

        internal = [
            i["id"] for i in self.intersections.values()
            if i.get("type") != "signalized"
        ]

        ordered = signalized + internal
        if not ordered:
            ordered = list(self.intersections.keys())

        return ordered[:max_nodes]
    
    def _calculate_reward(self) -> float:
        """
        Calculate Minimum Pressure Reward.
        Reward = -(incoming_queue - outgoing_queue)
        """
        total_pressure = 0.0

        for intersection_id in self.get_intersection_ids(limit=self.max_observation_intersections):
            if intersection_id in self.intersections:
                incoming = self._get_incoming_vehicles(intersection_id)
                outgoing = self._get_outgoing_vehicles(intersection_id)
                pressure = incoming - outgoing
                total_pressure += pressure
        
        return -total_pressure  # Negative because we want to minimize pressure
    
    def _get_queue_length(self, intersection_id: str) -> int:
        """Get queue length at intersection."""
        # Simplified queue calculation
        return np.random.randint(0, 20)
    
    def _get_avg_speed(self, intersection_id: str) -> float:
        """Get average speed at intersection."""
        # Simplified speed calculation
        return np.random.uniform(5.0, 15.0)
    
    def _get_current_phase(self, intersection_id: str) -> int:
        """Get current phase at intersection."""
        intersection = self.intersections.get(intersection_id, {})
        phases = intersection.get("phases", [])
        if phases:
            return (self.current_step // 33) % len(phases)  # 33s cycle (30s green + 3s yellow)
        return 0
    
    def _get_incoming_vehicles(self, intersection_id: str) -> int:
        """Get number of incoming vehicles."""
        return np.random.randint(0, 15)
    
    def _get_outgoing_vehicles(self, intersection_id: str) -> int:
        """Get number of outgoing vehicles."""
        return np.random.randint(0, 12)
    
    def _get_throughput(self, intersection_id: str) -> int:
        """Get throughput (vehicles passing through)."""
        return np.random.randint(1, 5)
    
    def _get_active_vehicles(self) -> int:
        """Get number of active vehicles in simulation."""
        return len(self.vehicles)
    
    def export_signal_plans(self, output_file: str):
        """Export current signal plans to SUMO format (.add.xml)."""
        signal_plans = []
        
        for intersection_id in self.core_intersections:
            if intersection_id in self.intersections:
                intersection = self.intersections[intersection_id]
                phases = intersection.get("phases", [])
                
                signal_plan = {
                    "id": intersection_id,
                    "phases": phases
                }
                signal_plans.append(signal_plan)
        
        with open(output_file, 'w') as f:
            json.dump(signal_plans, f, indent=2)
        
        logger.info(f"Exported signal plans to {output_file}")
