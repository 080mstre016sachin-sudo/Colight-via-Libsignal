#!/usr/bin/env python3
"""
Fix roadnet.json structure to include core intersections with proper names
"""

import json
import sys
from pathlib import Path

def fix_roadnet_structure():
    """Fix roadnet.json to include core intersections with proper names"""
    print("🔧 Fixing roadnet.json structure...")
    
    # Load current roadnet
    with open('roadnet.json', 'r') as f:
        roadnet_data = json.load(f)
    
    # Core intersections mapping
    core_intersections = {
        "Kandevtasthan": {
            "x": 300,
            "y": 400,
            "type": "signalized",
            "phases": [
                {"id": 0, "duration": 40},
                {"id": 1, "duration": 3},
                {"id": 2, "duration": 40},
                {"id": 3, "duration": 3}
            ]
        },
        "Kesharmahal": {
            "x": 500,
            "y": 400,
            "type": "signalized", 
            "phases": [
                {"id": 0, "duration": 40},
                {"id": 1, "duration": 3},
                {"id": 2, "duration": 40},
                {"id": 3, "duration": 3}
            ]
        },
        "Pulchowk_North": {
            "x": 700,
            "y": 350,
            "type": "signalized",
            "phases": [
                {"id": 0, "duration": 40},
                {"id": 1, "duration": 3},
                {"id": 2, "duration": 40},
                {"id": 3, "duration": 3}
            ]
        },
        "Pulchowk_South": {
            "x": 700,
            "y": 450,
            "type": "signalized",
            "phases": [
                {"id": 0, "duration": 40},
                {"id": 1, "duration": 3},
                {"id": 2, "duration": 40},
                {"id": 3, "duration": 3}
            ]
        },
        "Thapathali": {
            "x": 900,
            "y": 400,
            "type": "signalized",
            "phases": [
                {"id": 0, "duration": 40},
                {"id": 1, "duration": 3},
                {"id": 2, "duration": 40},
                {"id": 3, "duration": 3}
            ]
        }
    }
    
    # Add core intersections to roadnet
    new_intersections = []
    
    # Add core intersections first
    for intersection_id, intersection_data in core_intersections.items():
        # Create lanes for the intersection
        lanes = []
        for direction in ["north", "south", "east", "west"]:
            for lane_num in range(3):  # 3 lanes per direction
                lanes.append({
                    "id": f"{intersection_id}_{direction}_{lane_num}",
                    "type": "incoming" if lane_num < 2 else "outgoing"
                })
        
        intersection = {
            "id": intersection_id,
            "x": intersection_data["x"],
            "y": intersection_data["y"],
            "type": intersection_data["type"],
            "virtual": False,
            "phases": intersection_data["phases"],
            "lanes": lanes
        }
        new_intersections.append(intersection)
    
    # Keep existing virtual intersections but ensure they don't conflict
    existing_ids = {int["id"] for int in roadnet_data["intersections"]}
    
    for intersection in roadnet_data["intersections"]:
        if intersection["id"] not in core_intersections:
            new_intersections.append(intersection)
    
    # Update roadnet data
    roadnet_data["intersections"] = new_intersections
    
    # Create road links between core intersections
    road_links = []
    
    # Create connections between consecutive intersections
    core_ids = list(core_intersections.keys())
    for i in range(len(core_ids) - 1):
        from_id = core_ids[i]
        to_id = core_ids[i + 1]
        
        from_data = core_intersections[from_id]
        to_data = core_intersections[to_id]
        
        # Calculate distance
        distance = ((to_data["x"] - from_data["x"])**2 + (to_data["y"] - from_data["y"])**2)**0.5
        
        road_link = {
            "id": f"{from_id}_to_{to_id}",
            "from": from_id,
            "to": to_id,
            "length": int(distance),
            "speed": 13.89,
            "laneNumber": 3
        }
        road_links.append(road_link)
    
    # Add existing road links
    existing_link_ids = {link["id"] for link in road_links}
    for road_link in roadnet_data.get("road_links", []):
        if road_link["id"] not in existing_link_ids:
            road_links.append(road_link)
    
    roadnet_data["road_links"] = road_links
    
    # Save fixed roadnet
    with open('roadnet.json', 'w') as f:
        json.dump(roadnet_data, f, indent=2)
    
    print("✅ Fixed roadnet.json structure")
    print(f"Added {len(core_intersections)} core intersections")
    print(f"Total intersections: {len(roadnet_data['intersections'])}")
    print(f"Total road links: {len(roadnet_data['road_links'])}")
    
    return True

def update_roadnet_log():
    """Update roadnet_log.json for frontend"""
    print("🔄 Updating roadnet_log.json...")
    
    # Load current roadnet
    with open('roadnet.json', 'r') as f:
        roadnet_data = json.load(f)
    
    # Create roadnet log for frontend
    roadnet_log = {
        "intersections": [],
        "road_links": [],
        "coordinates": {}
    }
    
    # Add core intersections to log
    core_intersections = ["Kandevtasthan", "Kesharmahal", "Pulchowk_North", "Pulchowk_South", "Thapathali"]
    
    for intersection in roadnet_data["intersections"]:
        if intersection["id"] in core_intersections:
            roadnet_log["intersections"].append({
                "id": intersection["id"],
                "x": intersection["x"],
                "y": intersection["y"],
                "type": intersection["type"],
                "lanes": intersection["lanes"]
            })
            
            roadnet_log["coordinates"][intersection["id"]] = {
                "x": intersection["x"],
                "y": intersection["y"]
            }
    
    # Add road links between core intersections
    for road_link in roadnet_data["road_links"]:
        from_id = road_link["from"]
        to_id = road_link["to"]
        
        if from_id in core_intersections and to_id in core_intersections:
            roadnet_log["road_links"].append({
                "id": road_link["id"],
                "from": from_id,
                "to": to_id,
                "length": road_link["length"],
                "speed": road_link["speed"],
                "lanes": road_link["laneNumber"]
            })
    
    # Save roadnet log
    with open('frontend/data/roadnet_log.json', 'w') as f:
        json.dump(roadnet_log, f, indent=2)
    
    print("✅ Updated roadnet_log.json")
    print(f"Log contains {len(roadnet_log['intersections'])} core intersections")
    print(f"Log contains {len(roadnet_log['road_links'])} road links")
    
    return True

def main():
    """Main fix function"""
    print("🔧 CityFlow Roadnet Structure Fix")
    print("=" * 50)
    
    # Fix roadnet structure
    roadnet_fixed = fix_roadnet_structure()
    
    # Update roadnet log
    log_updated = update_roadnet_log()
    
    print("\n" + "=" * 50)
    print("📊 FIX SUMMARY")
    print("=" * 50)
    print(f"Roadnet structure fixed: {'✅' if roadnet_fixed else '❌'}")
    print(f"Roadnet log updated: {'✅' if log_updated else '❌'}")
    
    if roadnet_fixed and log_updated:
        print("\n🎉 ROADNET STRUCTURE FIXED!")
        print("Core intersections now properly mapped for CityFlow")
    else:
        print("\n⚠️  ISSUES REMAIN - Check the error messages above")

if __name__ == "__main__":
    main()
