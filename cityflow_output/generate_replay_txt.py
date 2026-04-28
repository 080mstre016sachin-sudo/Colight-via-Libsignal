#!/usr/bin/env python3
"""
Generate CityFlow replay.txt from flow.json data
This creates a text-based replay file compatible with CityFlow simulator
"""

import json
from pathlib import Path
from datetime import datetime

def generate_replay_txt(flow_file="flow.json", roadnet_file="roadnet.json", output_file="replay.txt"):
    """Generate replay.txt from flow.json with proper routes"""
    
    try:
        # Load flow data
        with open(flow_file, 'r') as f:
            flow_data = json.load(f)
        
        # Load roadnet data for route generation
        with open(roadnet_file, 'r') as f:
            roadnet_data = json.load(f)
        
        vehicles = flow_data.get("vehicles", [])
        road_links = roadnet_data.get("road_links", [])
        intersections = roadnet_data.get("intersections", [])
        
        print(f"Loaded {len(vehicles)} vehicles from {flow_file}")
        print(f"Loaded {len(road_links)} road links from {roadnet_file}")
        
        # Create road ID mapping for route generation
        road_ids = [road.get("id", "") for road in road_links if road.get("id")]
        
        # Generate replay.txt content
        replay_lines = []
        
        # Header
        replay_lines.append(f"# CityFlow Replay File")
        replay_lines.append(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        replay_lines.append(f"# Total Vehicles: {len(vehicles)}")
        replay_lines.append(f"# Simulation Time: 3600 seconds (1 hour)")
        replay_lines.append("")
        
        # Vehicle entries with routes
        for idx, vehicle in enumerate(vehicles):
            vehicle_id = vehicle.get("id", "unknown")
            vehicle_type = vehicle.get("type", "car")
            depart_time = vehicle.get("depart", 0)
            original_route = vehicle.get("route", "")
            length = vehicle.get("length", 4.8)
            width = vehicle.get("width", 1.8)
            max_speed = vehicle.get("maxSpeed", 13.89)
            accel = vehicle.get("accel", 2.6)
            
            # Generate a simple route if empty
            if not original_route or original_route == "":
                # Use a simple route through available roads
                if road_ids:
                    # Pick 2-3 random roads for route
                    import random
                    num_roads = min(3, len(road_ids))
                    route_roads = random.sample(road_ids, num_roads)
                    route = ";".join(route_roads)
                else:
                    route = "default_route"
            else:
                route = original_route
            
            # Format: id,type,depart,route,length,width,maxSpeed,accel
            replay_line = f"{vehicle_id},{vehicle_type},{depart_time:.2f},{route},{length},{width},{max_speed},{accel}"
            replay_lines.append(replay_line)
        
        # Write to file
        with open(output_file, 'w') as f:
            f.write('\n'.join(replay_lines))
        
        print(f"✅ Generated {output_file} with {len(vehicles)} vehicle entries")
        return True
        
    except Exception as e:
        print(f"❌ Error generating replay.txt: {e}")
        return False

def generate_roadnet_log(roadnet_file="roadnet.json", output_file="roadnet_log.json"):
    """Generate roadnet_log.json for visualization"""
    
    try:
        # Load roadnet data
        with open(roadnet_file, 'r') as f:
            roadnet_data = json.load(f)
        
        intersections = roadnet_data.get("intersections", [])
        roads = roadnet_data.get("roads", [])
        
        # Create simplified roadnet log
        roadnet_log = {
            "intersections": [],
            "roads": [],
            "total_intersections": len(intersections),
            "total_roads": len(roads)
        }
        
        # Process intersections
        for intersection in intersections:
            intersection_id = intersection.get("id", "")
            x = intersection.get("x", 0)
            y = intersection.get("y", 0)
            intersection_type = intersection.get("type", "unsignalized")
            virtual = intersection.get("virtual", False)
            
            # Only include non-virtual intersections
            if not virtual:
                roadnet_log["intersections"].append({
                    "id": intersection_id,
                    "x": x,
                    "y": y,
                    "type": intersection_type,
                    "phases": intersection.get("phases", [])
                })
        
        # Process roads
        for road in roads:
            road_id = road.get("id", "")
            road_log = {
                "id": road_id,
                "from": road.get("from", ""),
                "to": road.get("to", ""),
                "length": road.get("length", 0),
                "lanes": road.get("lanes", 1)
            }
            roadnet_log["roads"].append(road_log)
        
        # Write to file
        with open(output_file, 'w') as f:
            json.dump(roadnet_log, f, indent=2)
        
        print(f"✅ Generated {output_file} with {len(roadnet_log['intersections'])} intersections")
        return True
        
    except Exception as e:
        print(f"❌ Error generating roadnet_log.json: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Generating CityFlow replay files...")
    
    # Check if we're in the right directory
    import os
    current_dir = os.getcwd()
    print(f"Current directory: {current_dir}")
    
    # Check if files exist
    if not os.path.exists("flow.json"):
        print("❌ flow.json not found in current directory")
        exit(1)
    if not os.path.exists("roadnet.json"):
        print("❌ roadnet.json not found in current directory")
        exit(1)
    
    # Generate replay.txt
    success1 = generate_replay_txt()
    
    # Generate roadnet_log.json
    success2 = generate_roadnet_log()
    
    if success1 and success2:
        print("✅ All replay files generated successfully!")
    else:
        print("❌ Some files failed to generate")
