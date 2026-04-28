"""
LibSignal Converter - SUMO to CityFlow Data Conversion
Handles network and flow transformation with proper calibration
"""

import xml.etree.ElementTree as ET
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class Converter:
    """
    SUMO to CityFlow converter with calibration guards.
    """
    
    def __init__(self, output_dir: str = "cityflow_output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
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
            "bus": {"length": 12.0, "width": 2.5, "maxSpeed": 13.89, "accel": 1.0},
            "car": {"length": 4.8, "width": 1.8, "maxSpeed": 15.5, "accel": 2.2},
            "motorcycle": {"length": 2.1, "width": 0.8, "maxSpeed": 13.5, "accel": 2.4}
        }
        
        # Signal timing parameters
        self.signal_params = {
            "cycle_time": 33,  # 30s green + 3s yellow
            "yellow_time": 3,
            "phases": 4
        }
    
    def convert_network(self, network_file: str) -> str:
        """
        Convert SUMO Network.net.xml to CityFlow roadnet.json.
        
        Args:
            network_file: Path to SUMO network file
            
        Returns:
            Path to generated roadnet.json
        """
        logger.info(f"Converting network: {network_file}")
        
        try:
            tree = ET.parse(network_file)
            root = tree.getroot()
            
            roadnet = {
                "intersections": [],
                "road_links": [],
                "lanes": []
            }
            
            # Parse junctions
            for junction in root.findall(".//junction"):
                intersection = self._convert_junction(junction)
                roadnet["intersections"].append(intersection)
            
            # Parse edges
            for edge in root.findall(".//edge"):
                if edge.get("function") != "internal":
                    road_links, lanes = self._convert_edge(edge)
                    roadnet["road_links"].extend(road_links)
                    roadnet["lanes"].extend(lanes)
            
            # Save roadnet.json
            output_file = self.output_dir / "roadnet.json"
            with open(output_file, 'w') as f:
                json.dump(roadnet, f, indent=2)
            
            logger.info(f"Roadnet saved: {output_file}")
            return str(output_file)
            
        except Exception as e:
            logger.error(f"Error converting network: {e}")
            raise
    
    def convert_flow(self, routes_file: str, network_file: str) -> str:
        """
        Convert SUMO calibrated_routes.rou.xml to CityFlow flow.json.
        Uses SUMO router to generate full edge-by-edge paths.
        
        Args:
            routes_file: Path to SUMO routes file
            network_file: Path to SUMO network file
            
        Returns:
            Path to generated flow.json
        """
        logger.info(f"Converting flow: {routes_file}")
        
        try:
            # First, run SUMO router to generate full paths
            routed_file = self._run_sumo_router(routes_file, network_file)
            
            # Parse routed file
            tree = ET.parse(routed_file)
            root = tree.getroot()
            
            flow = {
                "vehicles": []
            }
            
            # Parse vehicles with chronological sorting
            vehicles = []
            for vehicle in root.findall(".//vehicle"):
                vehicle_data = self._convert_vehicle(vehicle)
                vehicles.append(vehicle_data)
            
            # Sort by departure time
            vehicles.sort(key=lambda x: float(x.get("depart", 0)))
            flow["vehicles"] = vehicles
            
            # Save flow.json
            output_file = self.output_dir / "flow.json"
            with open(output_file, 'w') as f:
                json.dump(flow, f, indent=2)
            
            logger.info(f"Flow saved: {output_file} ({len(vehicles)} vehicles)")
            return str(output_file)
            
        except Exception as e:
            logger.error(f"Error converting flow: {e}")
            raise
    
    def _run_sumo_router(self, routes_file: str, network_file: str) -> str:
        """
        Run SUMO router to generate full edge-by-edge paths.
        
        Args:
            routes_file: Path to SUMO routes file
            network_file: Path to SUMO network file
            
        Returns:
            Path to routed file
        """
        routed_file = self.output_dir / "routed_routes.rou.xml"
        
        try:
            cmd = [
                "duarouter",
                "--net-file", network_file,
                "--route-files", routes_file,
                "--output-file", str(routed_file),
                "--repair",
                "--ignore-errors"
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                logger.warning(f"SUMO router failed: {result.stderr}")
                # Fall back to original file
                return routes_file
            
            logger.info("SUMO router completed successfully")
            return str(routed_file)
            
        except FileNotFoundError:
            logger.warning("SUMO router not found, using original routes")
            return routes_file
        except Exception as e:
            logger.warning(f"Error running SUMO router: {e}")
            return routes_file
    
    def generate_config(self, roadnet_file: str, flow_file: str) -> str:
        """
        Generate CityFlow config.json with calibration guards.
        
        Args:
            roadnet_file: Path to roadnet.json
            flow_file: Path to flow.json
            
        Returns:
            Path to generated config.json
        """
        config = {
            "interval": 1,
            "seed": 42,
            "dir": ".",
            "roadnetFile": Path(roadnet_file).name,
            "flowFile": Path(flow_file).name,
            "rlTrafficLight": True,
            "laneChange": False,  # Calibration guard: disable dynamic routing
            "gui": False,
            "saveReplay": True,
            "replayLogFile": "replay.txt",
            "roadnetLogFile": "roadnet_log.json",
            "threadNum": 4,
            "start_time": 28800,  # 08:00 AM for warm-up period
            "end": 36000  # 10:00 AM for full study period
        }
        
        output_file = self.output_dir / "config.json"
        with open(output_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Config saved: {output_file}")
        return str(output_file)
    
    def _convert_junction(self, junction: ET.Element) -> Dict:
        """Convert SUMO junction to CityFlow intersection."""
        junction_id = junction.get("id")
        junction_type = junction.get("type")
        
        # Mark as virtual if not signalized and not core intersection
        is_virtual = (junction_type != "traffic_light" and 
                      junction_id not in self.core_intersections)
        
        # Generate phases for signalized intersections
        phases = []
        if junction_type == "traffic_light":
            for i in range(self.signal_params["phases"]):
                if i < self.signal_params["phases"] - 1:
                    # Green phase
                    phases.append({
                        "duration": self.signal_params["cycle_time"] - self.signal_params["yellow_time"],
                        "minDuration": 25,
                        "maxDuration": 35,
                        "phase": self._generate_phase_state(i, "green")
                    })
                else:
                    # Yellow phase
                    phases.append({
                        "duration": self.signal_params["yellow_time"],
                        "minDuration": 3,
                        "maxDuration": 3,
                        "phase": self._generate_phase_state(i, "yellow")
                    })
        
        return {
            "id": junction_id,
            "x": float(junction.get("x", 0)),
            "y": float(junction.get("y", 0)),
            "type": "signalized" if junction_type == "traffic_light" else "unsignalized",
            "virtual": is_virtual,
            "phases": phases,
            "lanes": self._get_junction_lanes(junction)
        }
    
    def _convert_edge(self, edge: ET.Element) -> tuple:
        """Convert SUMO edge to CityFlow road_links and lanes."""
        edge_id = edge.get("id")
        from_node = edge.get("from")
        to_node = edge.get("to")
        
        road_links = []
        lanes = []
        
        for lane in edge.findall(".//lane"):
            lane_index = int(lane.get("index", 0))
            lane_id = lane.get("id")
            
            # Road link
            road_link = {
                "id": f"{edge_id}_{lane_index}",
                "from": from_node,
                "to": to_node,
                "length": float(lane.get("length", 100)),
                "speed": float(lane.get("speed", 13.89)),
                "width": float(lane.get("width", 3.5)),
                "laneNumber": lane_index,
                "direction": "forward"
            }
            road_links.append(road_link)
            
            # Lane
            lane_data = {
                "id": lane_id,
                "index": lane_index,
                "length": float(lane.get("length", 100)),
                "speed": float(lane.get("speed", 13.89)),
                "width": float(lane.get("width", 3.5)),
                "maxSpeed": float(lane.get("speed", 13.89))
            }
            lanes.append(lane_data)
        
        return road_links, lanes
    
    def _convert_vehicle(self, vehicle: ET.Element) -> Dict:
        """Convert SUMO vehicle to CityFlow vehicle."""
        vehicle_type = vehicle.get("type", "car")
        
        # Get vehicle profile
        profile = self.vehicle_profiles.get(vehicle_type, self.vehicle_profiles["car"])
        
        # Get route
        inline_route = vehicle.find("route")
        route_edges = []
        if inline_route is not None:
            route_edges = [edge for edge in inline_route.get("edges", "").split() if edge]
        
        # Convert to road_link IDs
        route_links = [f"{edge}_0" for edge in route_edges]
        
        return {
            "id": vehicle.get("id"),
            "type": vehicle_type,
            "depart": float(vehicle.get("depart", 0)),
            "route": " ".join(route_links),
            "route_edges": route_links,
            "length": profile["length"],
            "width": profile["width"],
            "maxSpeed": profile["maxSpeed"],
            "accel": profile["accel"]
        }
    
    def _generate_phase_state(self, phase_index: int, phase_type: str) -> str:
        """Generate phase state string."""
        if phase_type == "green":
            # Standard 4-phase green patterns
            patterns = ["GGGGrrrr", "rrrrGGGG", "GGrrrrGG", "rrGGrrGG"]
            return patterns[phase_index % len(patterns)]
        else:
            # Yellow phase
            return "yyyyrrrr"
    
    def _get_junction_lanes(self, junction: ET.Element) -> List[Dict]:
        """Get lanes for junction."""
        lanes = []
        inc_lanes = junction.get("incLanes", "").split()
        int_lanes = junction.get("intLanes", "").split()
        
        for lane_id in inc_lanes:
            lanes.append({"id": lane_id, "type": "incoming"})
        for lane_id in int_lanes:
            lanes.append({"id": lane_id, "type": "internal"})
        
        return lanes
