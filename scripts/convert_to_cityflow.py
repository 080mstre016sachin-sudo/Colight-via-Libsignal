"""
Convert SUMO network and route files to CityFlow format.
Adapts the calibrated SUMO output for CoLight optimization.
"""

import xml.etree.ElementTree as ET
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class SUMOToCityFlowConverter:
    """Convert SUMO files to CityFlow compatible format."""
    
    def __init__(self, network_file: str, route_file: str, output_dir: str = "cityflow_data"):
        self.network_file = network_file
        self.route_file = route_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.net_data = None
        self.route_data = None
        self.intersections = []
        self.roads = []
        self.traffic_lights = {}
        
    def convert_network(self) -> str:
        """Convert SUMO .net.xml to CityFlow network.json."""
        logger.info("Converting SUMO network to CityFlow format...")
        
        try:
            tree = ET.parse(self.network_file)
            root = tree.getroot()
            
            # Parse junctions (intersections)
            junctions = root.findall(".//junction")
            for junction in junctions:
                if junction.get("type") == "traffic_light":
                    self._parse_traffic_light_junction(junction)
            
            # Parse edges (roads)
            edges = root.findall(".//edge")
            for edge in edges:
                if edge.get("function") != "internal":
                    self._parse_road(edge)
            
            # Parse connections
            connections = root.findall(".//connection")
            self._parse_connections(connections)
            
            # Generate CityFlow network structure
            cityflow_network = self._generate_cityflow_network()
            
            # Save to file
            output_file = self.output_dir / "network.json"
            with open(output_file, 'w') as f:
                json.dump(cityflow_network, f, indent=2)
            
            logger.info(f"Network converted successfully: {output_file}")
            return str(output_file)
            
        except Exception as e:
            logger.error(f"Network conversion failed: {e}")
            raise
    
    def convert_routes(self) -> str:
        """Convert SUMO routes to CityFlow vehicle trajectories."""
        logger.info("Converting SUMO routes to CityFlow format...")
        
        try:
            tree = ET.parse(self.route_file)
            root = tree.getroot()
            
            vehicles = []
            vehicle_id = 0
            
            # Parse routes and vehicles
            routes = root.findall(".//route")
            for route in routes:
                route_edges = route.get("edges").split()
                
                # Generate vehicles for this route
                num_vehicles = self._calculate_vehicle_count_for_route(route)
                
                for i in range(num_vehicles):
                    vehicle = {
                        "id": f"vehicle_{vehicle_id}",
                        "route": route_edges,
                        "depart": i * 2,  # Depart every 2 seconds
                        "type": "car"
                    }
                    vehicles.append(vehicle)
                    vehicle_id += 1
            
            # Create CityFlow flow file
            cityflow_flow = {
                "vehicles": vehicles
            }
            
            # Save to file
            output_file = self.output_dir / "flow.json"
            with open(output_file, 'w') as f:
                json.dump(cityflow_flow, f, indent=2)
            
            logger.info(f"Routes converted successfully: {output_file} ({len(vehicles)} vehicles)")
            return str(output_file)
            
        except Exception as e:
            logger.error(f"Route conversion failed: {e}")
            raise
    
    def _parse_traffic_light_junction(self, junction: ET.Element):
        """Parse traffic light junction information."""
        junction_id = junction.get("id")
        
        # Extract position
        x = float(junction.get("x", 0))
        y = float(junction.get("y", 0))
        
        # Get traffic light program (phases)
        tl_logic = None
        tl_logics = junction.getparent().findall(".//tlLogic")
        for tl in tl_logics:
            if tl.get("id") == junction_id:
                tl_logic = tl
                break
        
        phases = []
        if tl_logic is not None:
            phase_elements = tl_logic.findall(".//phase")
            for phase in phase_elements:
                phase_data = {
                    "duration": float(phase.get("duration", 30)),
                    "state": phase.get("state", "GGGGrrrr"),
                    "minDuration": float(phase.get("duration", 30)),
                    "maxDuration": float(phase.get("duration", 30)) * 2
                }
                phases.append(phase_data)
        
        intersection = {
            "id": junction_id,
            "x": x,
            "y": y,
            "type": "traffic_light",
            "phases": phases
        }
        
        self.intersections.append(intersection)
        self.traffic_lights[junction_id] = intersection
    
    def _parse_road(self, edge: ET.Element):
        """Parse road/edge information."""
        edge_id = edge.get("id")
        from_node = edge.get("from")
        to_node = edge.get("to")
        
        # Get lane information
        lanes = edge.findall(".//lane")
        lane_data = []
        for lane in lanes:
            lane_info = {
                "id": lane.get("id"),
                "length": float(lane.get("length", 100)),
                "speed": float(lane.get("speed", 13.89)),  # m/s (50 km/h default)
                "width": float(lane.get("width", 3.5))
            }
            lane_data.append(lane_info)
        
        road = {
            "id": edge_id,
            "from": from_node,
            "to": to_node,
            "lanes": lane_data
        }
        
        self.roads.append(road)
    
    def _parse_connections(self, connections: List[ET.Element]):
        """Parse connection information between roads."""
        for conn in connections:
            from_edge = conn.get("from")
            to_edge = conn.get("to")
            from_lane = conn.get("fromLane")
            to_lane = conn.get("toLane")
            tl_link = conn.get("tlLink", "0")
            
            # Store connection data for traffic light phase mapping
            if from_edge and to_edge:
                connection_key = f"{from_edge}_{to_edge}"
                # This would be used to map connections to traffic light phases
    
    def _calculate_vehicle_count_for_route(self, route: ET.Element) -> int:
        """Calculate number of vehicles for a given route based on calibration."""
        # For the calibrated 31,963 vehicle scenario
        # This would typically use the actual calibrated demand data
        base_count = 50  # Default vehicles per route
        
        # Adjust based on route characteristics
        route_edges = route.get("edges", "").split()
        if len(route_edges) > 5:  # Long routes get more vehicles
            base_count = int(base_count * 1.5)
        
        return base_count
    
    def _generate_cityflow_network(self) -> Dict:
        """Generate CityFlow network structure."""
        network = {
            "intersections": [],
            "roads": [],
            "trafficLights": {},
            "connections": []
        }
        
        # Add intersections
        for intersection in self.intersections:
            cityflow_intersection = {
                "id": intersection["id"],
                "x": intersection["x"],
                "y": intersection["y"],
                "type": "signalized"
            }
            network["intersections"].append(cityflow_intersection)
            
            # Add traffic light phases
            if intersection["phases"]:
                network["trafficLights"][intersection["id"]] = {
                    "phases": intersection["phases"]
                }
        
        # Add roads
        for road in self.roads:
            cityflow_road = {
                "id": road["id"],
                "start": road["from"],
                "end": road["to"],
                "lanes": road["lanes"]
            }
            network["roads"].append(cityflow_road)
        
        return network

def convert_video_data_to_cityflow_state(video_file: str, output_file: str = "cityflow_state.json"):
    """
    Convert video-calibrated data to CityFlow state format.
    Maps frame-wise vehicle counts to intersection states.
    """
    logger.info("Converting video data to CityFlow state format...")
    
    try:
        # Load video data
        if video_file.endswith('.csv'):
            video_df = pd.read_csv(video_file)
        else:
            video_df = pd.read_excel(video_file)
        
        # Ensure timestamp column exists
        if 'timestamp' not in video_df.columns:
            video_df['timestamp'] = range(len(video_df))
        
        # Convert to CityFlow state format
        cityflow_states = []
        
        for _, row in video_df.iterrows():
            timestamp = row.get('timestamp', 0)
            
            # Extract lane counts for each intersection
            # Assuming columns like: lane_0_0, lane_0_1, ... for intersection 0
            state = {
                "timestamp": timestamp,
                "intersections": {}
            }
            
            # Process each intersection (assuming 3 intersections: Kandevtasthan, Jwagal, Pulchowk)
            for intersection_idx in range(3):
                intersection_id = f"intersection_{intersection_idx}"
                
                # Extract lane counts
                lane_counts = []
                for lane_idx in range(12):  # Assuming max 12 lanes per intersection
                    lane_col = f"lane_{intersection_idx}_{lane_idx}"
                    if lane_col in row:
                        lane_counts.append(int(row[lane_col]))
                    else:
                        lane_counts.append(0)
                
                # Get current phase if available
                phase_col = f"phase_{intersection_idx}"
                current_phase = int(row.get(phase_col, 0)) % 4
                
                intersection_state = {
                    "lane_counts": lane_counts,
                    "current_phase": current_phase,
                    "phase_duration": 30  # Default phase duration
                }
                
                state["intersections"][intersection_id] = intersection_state
            
            cityflow_states.append(state)
        
        # Save to file
        with open(output_file, 'w') as f:
            json.dump(cityflow_states, f, indent=2)
        
        logger.info(f"Video data converted: {output_file} ({len(cityflow_states)} timesteps)")
        return output_file
        
    except Exception as e:
        logger.error(f"Video data conversion failed: {e}")
        raise

def main():
    """Main conversion function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert SUMO files to CityFlow format")
    parser.add_argument("--network", required=True, help="SUMO network file (.net.xml)")
    parser.add_argument("--routes", required=True, help="SUMO routes file (.rou.xml)")
    parser.add_argument("--video", help="Video-calibrated data file (CSV/Excel)")
    parser.add_argument("--output", default="cityflow_data", help="Output directory")
    
    args = parser.parse_args()
    
    # Initialize converter
    converter = SUMOToCityFlowConverter(args.network, args.routes, args.output)
    
    # Convert network and routes
    network_file = converter.convert_network()
    routes_file = converter.convert_routes()
    
    # Convert video data if provided
    if args.video:
        state_file = convert_video_data_to_cityflow_state(
            args.video, 
            f"{args.output}/cityflow_state.json"
        )
        print(f"State file: {state_file}")
    
    print(f"Conversion completed!")
    print(f"Network: {network_file}")
    print(f"Routes: {routes_file}")

if __name__ == "__main__":
    main()
