#!/usr/bin/env python3
"""
Create a proper CityFlow config.json that matches the CityFlow engine specification.
The current config has frontend-specific structure that CityFlow doesn't understand.
"""

import json
from pathlib import Path

def create_cityflow_config():
    """Create a CityFlow-compatible config.json."""
    
    config = {
        "interval": 1,
        "seed": 42,
        "dir": ".",
        "roadnetFile": "roadnet.json",
        "flowFile": "flow.json",
        "rlTrafficLight": True,
        "laneChange": False,
        "gui": False,
        "saveReplay": True,
        "replayLogFile": "replay.txt",
        "roadnetLogFile": "roadnet_log.json",
        "threadNum": 4,
        "end": 3600,
        "startTime": 28800,
        "endTime": 32400
    }
    
    # Save CityFlow config
    output_file = Path("cityflow_output/config.json")
    with open(output_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ Created CityFlow-compatible config.json")
    print(f"   Interval: {config['interval']}")
    print(f"   End time: {config['end']} steps")
    print(f"   Roadnet: {config['roadnetFile']}")
    print(f"   Flow: {config['flowFile']}")
    print(f"   Replay: {config['replayLogFile']}")

if __name__ == "__main__":
    print("Creating CityFlow-compatible config.json...")
    create_cityflow_config()
