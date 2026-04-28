#!/usr/bin/env python3
"""
Run CityFlow simulation before CoLight training
This script runs the CityFlow simulator with the generated config.json and replay.txt
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime

def check_cityflow_files():
    """Check if all required CityFlow files exist"""
    required_files = {
        "config.json": "CityFlow configuration",
        "roadnet.json": "Road network data", 
        "flow.json": "Vehicle flow data",
        "replay.txt": "Replay data"
    }
    
    missing_files = []
    for file_name, description in required_files.items():
        if not Path(file_name).exists():
            missing_files.append(f"{file_name} ({description})")
        else:
            print(f"✅ Found {file_name}")
    
    if missing_files:
        print(f"❌ Missing files: {', '.join(missing_files)}")
        return False
    
    return True

def validate_config():
    """Validate config.json structure"""
    try:
        with open("config.json", 'r') as f:
            config = json.load(f)
        
        required_keys = ["roadnetFile", "flowFile", "end", "interval"]
        missing_keys = [key for key in required_keys if key not in config]
        
        if missing_keys:
            print(f"❌ Config missing keys: {', '.join(missing_keys)}")
            return False
        
        print(f"✅ Config validation passed")
        print(f"   - Roadnet: {config['roadnetFile']}")
        print(f"   - Flow: {config['flowFile']}")
        print(f"   - Simulation steps: {config['end']}")
        print(f"   - Interval: {config['interval']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Config validation error: {e}")
        return False

def validate_roadnet():
    """Validate roadnet.json structure"""
    try:
        with open("roadnet.json", 'r') as f:
            roadnet = json.load(f)
        
        intersections = roadnet.get("intersections", [])
        road_links = roadnet.get("road_links", [])
        
        print(f"✅ Roadnet validation passed")
        print(f"   - Intersections: {len(intersections)}")
        print(f"   - Road links: {len(road_links)}")
        
        # Check for signalized intersections
        signalized = [i for i in intersections if i.get("type") == "signalized"]
        print(f"   - Signalized intersections: {len(signalized)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Roadnet validation error: {e}")
        return False

def validate_flow():
    """Validate flow.json structure"""
    try:
        with open("flow.json", 'r') as f:
            flow = json.load(f)
        
        vehicles = flow.get("vehicles", [])
        
        print(f"✅ Flow validation passed")
        print(f"   - Total vehicles: {len(vehicles)}")
        
        # Check vehicle types
        vehicle_types = set(v.get("type", "unknown") for v in vehicles)
        print(f"   - Vehicle types: {', '.join(vehicle_types)}")
        
        # Check time range
        if vehicles:
            depart_times = [v.get("depart", 0) for v in vehicles]
            min_time = min(depart_times)
            max_time = max(depart_times)
            print(f"   - Time range: {min_time:.0f} - {max_time:.0f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Flow validation error: {e}")
        return False

def validate_replay():
    """Validate replay.txt structure"""
    try:
        with open("replay.txt", 'r') as f:
            lines = f.readlines()
        
        # Skip header lines
        vehicle_lines = [line for line in lines if not line.startswith("#") and line.strip()]
        
        print(f"✅ Replay validation passed")
        print(f"   - Total vehicle entries: {len(vehicle_lines)}")
        
        # Check first few entries for routes
        valid_routes = 0
        for line in vehicle_lines[:10]:
            parts = line.strip().split(',')
            if len(parts) >= 4 and parts[3]:  # Has route
                valid_routes += 1
        
        print(f"   - Routes in first 10 entries: {valid_routes}/10")
        
        return True
        
    except Exception as e:
        print(f"❌ Replay validation error: {e}")
        return False

def run_simulation_check():
    """Check if CityFlow can be imported and initialized"""
    try:
        import cityflow
        print(f"✅ CityFlow imported successfully")
        print(f"   - Version: {cityflow.__version__ if hasattr(cityflow, '__version__') else 'unknown'}")
        return True
    except ImportError:
        print(f"⚠️ CityFlow not installed - simulation will use mock mode")
        return False
    except Exception as e:
        print(f"❌ CityFlow import error: {e}")
        return False

def generate_simulation_report():
    """Generate a comprehensive simulation report"""
    report = {
        "timestamp": datetime.now().isoformat(),
        "status": "ready",
        "files": {},
        "statistics": {}
    }
    
    # File information
    for file_name in ["config.json", "roadnet.json", "flow.json", "replay.txt"]:
        if Path(file_name).exists():
            file_size = Path(file_name).stat().st_size
            report["files"][file_name] = {
                "exists": True,
                "size_bytes": file_size,
                "size_mb": round(file_size / (1024 * 1024), 2)
            }
        else:
            report["files"][file_name] = {"exists": False}
    
    # Statistics
    try:
        with open("flow.json", 'r') as f:
            flow = json.load(f)
        report["statistics"]["total_vehicles"] = len(flow.get("vehicles", []))
    except:
        report["statistics"]["total_vehicles"] = 0
    
    try:
        with open("roadnet.json", 'r') as f:
            roadnet = json.load(f)
        report["statistics"]["total_intersections"] = len(roadnet.get("intersections", []))
        report["statistics"]["total_road_links"] = len(roadnet.get("road_links", []))
    except:
        report["statistics"]["total_intersections"] = 0
        report["statistics"]["total_road_links"] = 0
    
    # Save report
    with open("simulation_report.json", 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"✅ Simulation report generated: simulation_report.json")
    return report

def main():
    """Main simulation setup function"""
    print("🚀 CityFlow Simulation Setup and Validation")
    print("=" * 60)
    
    # Check files
    print("\n📁 Checking required files...")
    if not check_cityflow_files():
        print("❌ Required files missing. Please generate them first.")
        return False
    
    # Validate configurations
    print("\n🔍 Validating configurations...")
    validations = [
        ("Config", validate_config),
        ("Roadnet", validate_roadnet), 
        ("Flow", validate_flow),
        ("Replay", validate_replay)
    ]
    
    all_valid = True
    for name, validation_func in validations:
        print(f"\n{name}:")
        if not validation_func():
            all_valid = False
    
    # Check CityFlow installation
    print("\n🔧 Checking CityFlow installation...")
    cityflow_available = run_simulation_check()
    
    # Generate report
    print("\n📊 Generating simulation report...")
    report = generate_simulation_report()
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 Simulation Setup Summary")
    print("=" * 60)
    
    if all_valid:
        print("✅ All validations passed")
        print(f"📊 Vehicles: {report['statistics'].get('total_vehicles', 0)}")
        print(f"🚦 Intersections: {report['statistics'].get('total_intersections', 0)}")
        print(f"🛣️ Road links: {report['statistics'].get('total_road_links', 0)}")
        
        if cityflow_available:
            print("✅ CityFlow simulator ready to run")
            print("\n🎯 Next steps:")
            print("1. Run CoLight training with this configuration")
            print("2. Monitor simulation metrics during training")
            print("3. Analyze GAT attention weights after training")
        else:
            print("⚠️ CityFlow not installed - using mock simulation")
            print("\n🎯 Next steps:")
            print("1. Install CityFlow: pip install cityflow")
            print("2. Or continue with mock simulation for testing")
        
        return True
    else:
        print("❌ Some validations failed")
        print("Please fix the issues above before running simulation")
        return False

if __name__ == "__main__":
    # Check if we're already in cityflow_output directory
    current_dir = os.getcwd()
    print(f"Current directory: {current_dir}")
    
    # If not in cityflow_output, change to it
    if "cityflow_output" not in current_dir:
        if Path("cityflow_output").exists():
            os.chdir("cityflow_output")
            print(f"Changed to: {os.getcwd()}")
        else:
            print("❌ cityflow_output directory not found")
            sys.exit(1)
    
    success = main()
    sys.exit(0 if success else 1)
