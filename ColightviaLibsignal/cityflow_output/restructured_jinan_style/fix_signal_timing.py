import json
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fix_signal_timing(roadnet_data: dict, target_intersections: list) -> dict:
    """
    Fix signal timing for target intersections to have 160s cycle.
    
    Args:
        roadnet_data: Original roadnet.json data
        target_intersections: List of intersection IDs to fix
        
    Returns:
        Modified roadnet.json data with fixed signal timing
    """
    # New phase durations for 160s cycle
    # Phase 1: 50s (GGGGrrrr)
    # Phase 2: 50s (rrrrGGGG)
    # Phase 3: 50s (GGrrrrGG)
    # Phase 4: 10s (yyyyrrrr)
    new_durations = [50, 50, 50, 10]
    
    fixed_count = 0
    
    for intersection in roadnet_data.get("intersections", []):
        intersection_id = intersection.get("id", "")
        
        if intersection_id in target_intersections:
            phases = intersection.get("phases", [])
            
            if len(phases) == 4:
                # Update durations
                for i, phase in enumerate(phases):
                    old_duration = phase.get("duration", 0)
                    phase["duration"] = new_durations[i]
                    # Update min/max to allow some flexibility
                    phase["minDuration"] = max(5, new_durations[i] - 10)
                    phase["maxDuration"] = new_durations[i] + 10
                
                new_total = sum(p.get("duration", 0) for p in phases)
                logger.info(f"Fixed {intersection_id}: {old_duration}s cycle -> {new_total}s cycle")
                fixed_count += 1
            else:
                logger.warning(f"Intersection {intersection_id} has {len(phases)} phases, expected 4")
    
    logger.info(f"Fixed signal timing for {fixed_count} intersections")
    return roadnet_data

def main():
    """Main signal timing fix process."""
    logger.info("Starting signal timing fix...")
    
    # Target intersections (core corridor)
    target_intersections = [
        "Kandevtasthan",
        "Kesharmahal",
        "Pulchowk North"
    ]
    
    # Load roadnet.json from debug_fixed folder
    debug_dir = Path(__file__).parent / "debug_fixed"
    roadnet_path = debug_dir / "roadnet.json"
    
    if not roadnet_path.exists():
        logger.error(f"roadnet.json not found at {roadnet_path}")
        return
    
    with open(roadnet_path, 'r') as f:
        roadnet_data = json.load(f)
    
    logger.info(f"Loaded roadnet.json with {len(roadnet_data.get('intersections', []))} intersections")
    
    # Fix signal timing
    fixed_roadnet = fix_signal_timing(roadnet_data, target_intersections)
    
    # Save to signal_fixed folder
    output_dir = Path(__file__).parent / "signal_fixed"
    output_dir.mkdir(exist_ok=True)
    
    output_roadnet_path = output_dir / "roadnet.json"
    with open(output_roadnet_path, 'w') as f:
        json.dump(fixed_roadnet, f, indent=2)
    logger.info(f"Saved fixed roadnet to {output_roadnet_path}")
    
    # Copy flow.json and config.json from debug_fixed
    import shutil
    shutil.copy(debug_dir / "flow.json", output_dir / "flow.json")
    logger.info(f"Copied flow.json to {output_dir}")
    
    if (debug_dir / "config.json").exists():
        shutil.copy(debug_dir / "config.json", output_dir / "config.json")
        logger.info(f"Copied config.json to {output_dir}")
    
    logger.info("Signal timing fix completed successfully!")

if __name__ == "__main__":
    main()
