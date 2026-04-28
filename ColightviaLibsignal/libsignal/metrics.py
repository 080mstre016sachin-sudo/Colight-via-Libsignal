"""
LibSignal Metrics - Unified Metrics Module
Provides scientific consistency for performance evaluation
"""

import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

class Metrics:
    """
    Unified metrics for traffic signal control evaluation.
    Ensures scientific consistency across simulators.
    """
    
    def __init__(self):
        """Initialize metrics calculator."""
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.total_vehicles = 0
        self.completed_vehicles = 0
        self.total_travel_time = 0.0
        self.total_queue_length = 0.0
        self.total_throughput = 0.0
        self.step_count = 0
        self.accumulated_travel_time = 0.0
    
    def update(self, observation: Dict, info: Dict):
        """
        Update metrics with current observation.
        
        Args:
            observation: Dictionary of intersection observations
            info: Dictionary with simulation info
        """
        self.step_count += 1
        
        for intersection_id, obs in observation.items():
            # Update queue length
            queue_length = obs.get("queue_length", 0)
            self.total_queue_length += queue_length
            
            # Update throughput (vehicles passing through)
            throughput = obs.get("throughput", 0)
            self.total_throughput += throughput
        
        # Update vehicle counts
        self.total_vehicles = info.get("total_vehicles", 0)
        self.completed_vehicles = info.get("completed_vehicles", 0)
        
        # Accumulate travel time if provided
        if "total_travel_time" in info:
            self.accumulated_travel_time = info["total_travel_time"]
            self.total_travel_time = self.accumulated_travel_time
    
    def get_average_travel_time(self) -> float:
        """Calculate average travel time."""
        if self.completed_vehicles > 0:
            return self.accumulated_travel_time / self.completed_vehicles
        return 0.0
    
    def get_average_queue_length(self) -> float:
        """Calculate average queue length."""
        if self.step_count > 0:
            return self.total_queue_length / self.step_count
        return 0.0
    
    def get_throughput(self) -> float:
        """Calculate throughput (vehicles per step)."""
        if self.step_count > 0:
            return self.total_throughput / self.step_count
        return 0.0
    
    def get_summary(self) -> Dict:
        """Get metrics summary."""
        return {
            "average_travel_time": self.get_average_travel_time(),
            "average_queue_length": self.get_average_queue_length(),
            "throughput": self.get_throughput(),
            "total_vehicles": self.total_vehicles,
            "completed_vehicles": self.completed_vehicles,
            "completion_rate": self.completed_vehicles / self.total_vehicles if self.total_vehicles > 0 else 0.0
        }
    
    def print_summary(self):
        """Print metrics summary."""
        summary = self.get_summary()
        logger.info("=== Metrics Summary ===")
        logger.info(f"Average Travel Time: {summary['average_travel_time']:.2f}s")
        logger.info(f"Average Queue Length: {summary['average_queue_length']:.2f}")
        logger.info(f"Throughput: {summary['throughput']:.2f} vehicles/step")
        logger.info(f"Completion Rate: {summary['completion_rate']:.2%}")
