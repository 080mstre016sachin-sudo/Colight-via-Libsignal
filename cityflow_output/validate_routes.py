#!/usr/bin/env python3
"""
Validate that vehicle routes reference existing road_links in roadnet.json.
This helps identify why the simulation might not be working.
"""

import json
from pathlib import Path
from collections import Counter

def validate_routes():
    """Check if all road_link IDs in vehicle routes exist in roadnet.json."""
    roadnet_file = Path("cityflow_output/roadnet.json")
    flow_file = Path("cityflow_output/flow.json")
    
    # Load roadnet
    with open(roadnet_file, 'r') as f:
        roadnet = json.load(f)
    
    # Get all road_link IDs from roadnet
    road_link_ids = set()
    for road_link in roadnet.get("road_links", []):
        road_link_ids.add(road_link["id"])
    
    print(f"Total road_links in roadnet.json: {len(road_link_ids)}")
    
    # Load flow
    with open(flow_file, 'r') as f:
        flow = json.load(f)
    
    # Check all vehicle routes
    missing_links = Counter()
    total_route_links = 0
    vehicles_with_missing = 0
    
    for vehicle in flow.get("vehicles", []):
        route_edges = vehicle.get("route_edges", [])
        vehicle_has_missing = False
        
        for link_id in route_edges:
            total_route_links += 1
            if link_id not in road_link_ids:
                missing_links[link_id] += 1
                vehicle_has_missing = True
        
        if vehicle_has_missing:
            vehicles_with_missing += 1
    
    print(f"Total route link references: {total_route_links}")
    print(f"Vehicles with missing road_links: {vehicles_with_missing}")
    
    if missing_links:
        print(f"\n❌ Found {len(missing_links)} missing road_link IDs:")
        for link_id, count in missing_links.most_common(20):
            print(f"  {link_id}: referenced {count} times")
        
        # Save missing links for debugging
        with open("cityflow_output/missing_links.json", 'w') as f:
            json.dump(dict(missing_links), f, indent=2)
        print(f"\nMissing links saved to cityflow_output/missing_links.json")
    else:
        print(f"\n✅ All route links exist in roadnet.json")
    
    return len(missing_links) == 0

if __name__ == "__main__":
    print("Validating vehicle routes against roadnet.json...")
    is_valid = validate_routes()
    if is_valid:
        print("\n✅ Validation passed - routes are compatible with roadnet")
    else:
        print("\n❌ Validation failed - some routes reference non-existent road_links")
