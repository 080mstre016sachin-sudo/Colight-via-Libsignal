#!/usr/bin/env python3
"""
CityFlow Data Validation and Fix Script
Checks and fixes critical data integrity issues for CityFlow simulation
"""

import json
import sys
from pathlib import Path

def check_vehicle_sorting(flow_file):
    """Check if vehicles are chronologically sorted in flow.json"""
    print(f"Checking vehicle sorting in {flow_file}...")
    
    try:
        with open(flow_file, 'r') as f:
            data = json.load(f)
        
        vehicles = data['vehicles']
        print(f"Total vehicles: {len(vehicles)}")
        
        # Check first few vehicles
        print("First 10 vehicles:")
        for i, v in enumerate(vehicles[:10]):
            print(f"  {i}: {v['id']} - depart: {v['depart']}")
        
        # Check if sorted
        depart_times = [v['depart'] for v in vehicles]
        is_sorted = all(depart_times[i] <= depart_times[i+1] for i in range(len(depart_times)-1))
        print(f"Vehicles chronologically sorted: {is_sorted}")
        
        if not is_sorted:
            print("❌ VEHICLES NOT CHRONOLOGICALLY SORTED - This will cause CityFlow to fail!")
            # Find first out-of-order vehicle
            for i in range(len(depart_times)-1):
                if depart_times[i] > depart_times[i+1]:
                    print(f"First out-of-order at index {i}: {depart_times[i]} > {depart_times[i+1]}")
                    print(f"  Vehicle {i}: {vehicles[i]['id']} - depart: {depart_times[i]}")
                    print(f"  Vehicle {i+1}: {vehicles[i+1]['id']} - depart: {depart_times[i+1]}")
                    break
            return False
        else:
            print("✅ Vehicles are properly sorted")
            return True
            
    except Exception as e:
        print(f"Error checking vehicle sorting: {e}")
        return False

def sort_vehicles(flow_file):
    """Sort vehicles chronologically and save fixed flow.json"""
    print(f"Sorting vehicles in {flow_file}...")
    
    try:
        with open(flow_file, 'r') as f:
            data = json.load(f)
        
        vehicles = data['vehicles']
        
        # Sort by departure time
        vehicles_sorted = sorted(vehicles, key=lambda v: v['depart'])
        
        # Update data
        data['vehicles'] = vehicles_sorted
        
        # Save fixed file
        with open(flow_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"✅ Vehicles sorted and saved to {flow_file}")
        print(f"Sorted {len(vehicles)} vehicles chronologically")
        
        # Verify sorting
        depart_times = [v['depart'] for v in vehicles_sorted]
        is_sorted = all(depart_times[i] <= depart_times[i+1] for i in range(len(depart_times)-1))
        print(f"Verification: Vehicles sorted correctly = {is_sorted}")
        
        return True
        
    except Exception as e:
        print(f"Error sorting vehicles: {e}")
        return False

def check_roadnet_structure(roadnet_file):
    """Check roadnet.json structure for virtual nodes and traffic lights"""
    print(f"Checking roadnet structure in {roadnet_file}...")
    
    try:
        with open(roadnet_file, 'r') as f:
            data = json.load(f)
        
        intersections = data['intersections']
        print(f"Total intersections: {len(intersections)}")
        
        signalized_count = 0
        virtual_count = 0
        unsignalized_count = 0
        
        core_intersections = ["Kandevtasthan", "Kesharmahal", "Pulchowk_North", "Pulchowk_South", "Thapathali"]
        found_core = []
        
        for intersection in intersections:
            intersection_id = intersection.get('id', '')
            intersection_type = intersection.get('type', 'unknown')
            is_virtual = intersection.get('virtual', False)
            
            if intersection_type == 'signalized':
                signalized_count += 1
            elif intersection_type == 'unsignalized':
                unsignalized_count += 1
                if is_virtual:
                    virtual_count += 1
            
            # Check for core intersections
            for core in core_intersections:
                if core in intersection_id:
                    found_core.append(core)
                    print(f"  Found core intersection: {intersection_id} - Type: {intersection_type}")
        
        print(f"Signalized intersections: {signalized_count}")
        print(f"Unsignalized intersections: {unsignalized_count}")
        print(f"Virtual nodes: {virtual_count}")
        print(f"Core intersections found: {len(found_core)}/{len(core_intersections)}")
        
        # Check for missing core intersections
        missing_core = [core for core in core_intersections if core not in found_core]
        if missing_core:
            print(f"❌ Missing core intersections: {missing_core}")
            return False
        else:
            print("✅ All core intersections found")
            return True
            
    except Exception as e:
        print(f"Error checking roadnet structure: {e}")
        return False

def check_config_structure(config_file):
    """Check config.json structure and paths"""
    print(f"Checking config structure in {config_file}...")
    
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        required_sections = ['simulation', 'intersections', 'gat_model', 'data_files', 'visualization']
        
        for section in required_sections:
            if section not in config:
                print(f"❌ Missing config section: {section}")
                return False
            else:
                print(f"✅ Found config section: {section}")
        
        # Check simulation parameters
        sim = config['simulation']
        if 'total_steps' not in sim:
            print("❌ Missing total_steps in simulation config")
            return False
        
        # Check data files
        data_files = config['data_files']
        required_files = ['roadnet', 'baseline_replay', 'gat_replay', 'gat_attention']
        
        for file_key in required_files:
            if file_key not in data_files:
                print(f"❌ Missing data file config: {file_key}")
                return False
            else:
                print(f"✅ Found data file config: {file_key}")
        
        print("✅ Config structure is valid")
        return True
        
    except Exception as e:
        print(f"Error checking config structure: {e}")
        return False

def check_data_files_exist(data_dir):
    """Check if all required data files exist"""
    print(f"Checking data files in {data_dir}...")
    
    required_files = [
        'config.json',
        'roadnet_log.json', 
        'baseline_replay.json',
        'gat_replay.json',
        'gat_attention.json',
        'flow.json'
    ]
    
    missing_files = []
    
    for file_name in required_files:
        file_path = data_dir / file_name
        if file_path.exists():
            size = file_path.stat().st_size
            print(f"✅ {file_name} - {size:,} bytes")
        else:
            print(f"❌ {file_name} - MISSING")
            missing_files.append(file_name)
    
    if missing_files:
        print(f"❌ Missing {len(missing_files)} required files: {missing_files}")
        return False
    else:
        print("✅ All required data files exist")
        return True

def main():
    """Main validation function"""
    print("🔍 CityFlow Data Validation")
    print("=" * 50)
    
    current_dir = Path(".")
    data_dir = current_dir / "frontend" / "data"
    
    # Check data files exist
    files_exist = check_data_files_exist(data_dir)
    
    # Check config structure
    config_file = data_dir / "config.json"
    if config_file.exists():
        config_ok = check_config_structure(config_file)
    else:
        print("❌ Config file not found")
        config_ok = False
    
    # Check vehicle sorting
    flow_file = current_dir / "flow.json"
    if flow_file.exists():
        vehicles_sorted = check_vehicle_sorting(flow_file)
        
        # Fix sorting if needed
        if not vehicles_sorted:
            print("\n🔧 Attempting to fix vehicle sorting...")
            sort_vehicles(flow_file)
    else:
        print("❌ Flow file not found")
        vehicles_sorted = False
    
    # Check roadnet structure
    roadnet_file = current_dir / "roadnet.json"
    if roadnet_file.exists():
        roadnet_ok = check_roadnet_structure(roadnet_file)
    else:
        print("❌ Roadnet file not found")
        roadnet_ok = False
    
    print("\n" + "=" * 50)
    print("📊 VALIDATION SUMMARY")
    print("=" * 50)
    print(f"Data files exist: {'✅' if files_exist else '❌'}")
    print(f"Config structure: {'✅' if config_ok else '❌'}")
    print(f"Vehicles sorted: {'✅' if vehicles_sorted else '❌'}")
    print(f"Roadnet structure: {'✅' if roadnet_ok else '❌'}")
    
    all_ok = all([files_exist, config_ok, vehicles_sorted, roadnet_ok])
    
    if all_ok:
        print("\n🎉 ALL CHECKS PASSED - CityFlow should work correctly!")
    else:
        print("\n⚠️  ISSUES FOUND - CityFlow may fail to load")
        print("Run this script again after fixing the issues")
    
    return all_ok

if __name__ == "__main__":
    main()
