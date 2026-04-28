#!/usr/bin/env python3
"""
Fix vehicle routes in flow.json and replay.txt to use road_link IDs instead of edge IDs.
This script updates the existing converted files to match CityFlow requirements.
"""

import json
from pathlib import Path

def fix_flow_json():
    """Convert edge IDs to road_link IDs in flow.json."""
    flow_file = Path("cityflow_output/flow.json")
    
    with open(flow_file, 'r') as f:
        flow = json.load(f)
    
    print(f"Processing {len(flow['vehicles'])} vehicles...")
    
    for vehicle in flow['vehicles']:
        route_edges = vehicle.get('route_edges', [])
        if route_edges:
            # Convert edge IDs to road_link IDs (append _0 for lane 0)
            # Handle both formats: edge IDs that already have _0 and those that don't
            route_links = []
            for edge in route_edges:
                if not edge.endswith('_0'):
                    route_links.append(f"{edge}_0")
                else:
                    route_links.append(edge)
            vehicle['route_edges'] = route_links
            vehicle['route'] = ' '.join(route_links)
    
    # Save updated flow.json
    with open(flow_file, 'w') as f:
        json.dump(flow, f, indent=2)
    
    print(f"✅ Updated flow.json with road_link IDs")

def fix_replay_txt():
    """Convert edge IDs to road_link IDs in replay.txt."""
    replay_file = Path("cityflow_output/replay.txt")
    
    with open(replay_file, 'r') as f:
        lines = f.readlines()
    
    print(f"Processing replay.txt...")
    
    new_lines = []
    for line in lines:
        if line.startswith('#') or not line.strip():
            new_lines.append(line)
        else:
            parts = line.strip().split(',')
            if len(parts) >= 4:
                # Convert route (field 3) from edge IDs to road_link IDs
                route = parts[3]
                if route:
                    edge_ids = route.split()
                    # Handle both formats: edge IDs that already have _0 and those that don't
                    road_links = []
                    for edge in edge_ids:
                        if not edge.endswith('_0'):
                            road_links.append(f"{edge}_0")
                        else:
                            road_links.append(edge)
                    parts[3] = ' '.join(road_links)
                new_lines.append(','.join(parts) + '\n')
            else:
                new_lines.append(line)
    
    # Save updated replay.txt
    with open(replay_file, 'w') as f:
        f.writelines(new_lines)
    
    print(f"✅ Updated replay.txt with road_link IDs")

if __name__ == "__main__":
    print("Fixing vehicle routes to use road_link IDs...")
    fix_flow_json()
    fix_replay_txt()
    print("✅ All files updated successfully!")
