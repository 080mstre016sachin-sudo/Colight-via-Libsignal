#!/usr/bin/env python3
"""
Create a simplified roadnet.json with standard CityFlow-compatible structure.
This fixes the complex phase states that CityFlow doesn't understand.
"""

import json
from pathlib import Path

def create_simple_roadnet():
    """Create a simplified roadnet.json with standard CityFlow format."""
    
    # Load existing roadnet to get the road_links
    with open("cityflow_output/roadnet.json", 'r') as f:
        roadnet = json.load(f)
    
    # Keep the road_links as they are
    road_links = roadnet.get("road_links", [])
    
    # Create simplified intersections with standard CityFlow phase states
    intersections = []
    
    # Process existing intersections
    for intersection in roadnet.get("intersections", []):
        if intersection.get("virtual", False):
            # Keep virtual intersections as-is
            intersections.append(intersection)
        elif intersection.get("type") == "signalized":
            # Simplify signalized intersections with standard 4-phase patterns
            simplified = {
                "id": intersection["id"],
                "x": intersection["x"],
                "y": intersection["y"],
                "type": "signalized",
                "virtual": False,
                "phases": [
                    {
                        "duration": 30,
                        "minDuration": 25,
                        "maxDuration": 35,
                        "phase": "GGGGrrrr"
                    },
                    {
                        "duration": 3,
                        "minDuration": 3,
                        "maxDuration": 3,
                        "phase": "yyyyrrrr"
                    },
                    {
                        "duration": 30,
                        "minDuration": 25,
                        "maxDuration": 35,
                        "phase": "rrrrGGGG"
                    },
                    {
                        "duration": 3,
                        "minDuration": 3,
                        "maxDuration": 3,
                        "phase": "rrrryyyy"
                    }
                ],
                "lanes": intersection.get("lanes", [])
            }
            intersections.append(simplified)
        else:
            # Keep unsignalized intersections as-is
            intersections.append(intersection)
    
    # Create new simplified roadnet
    simplified_roadnet = {
        "intersections": intersections,
        "road_links": road_links,
        "lanes": roadnet.get("lanes", [])
    }
    
    # Save simplified roadnet
    output_file = Path("cityflow_output/roadnet.json")
    with open(output_file, 'w') as f:
        json.dump(simplified_roadnet, f, indent=2)
    
    print(f"✅ Created simplified roadnet.json with {len(intersections)} intersections")
    print(f"   Signalized intersections: {len([i for i in intersections if i.get('type') == 'signalized'])}")
    print(f"   Virtual intersections: {len([i for i in intersections if i.get('virtual', False)])}")
    print(f"   Road links: {len(road_links)}")

if __name__ == "__main__":
    print("Creating simplified roadnet.json with standard CityFlow format...")
    create_simple_roadnet()
