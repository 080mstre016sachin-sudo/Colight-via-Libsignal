"""
ID Remapping Script for CityFlow Files
Remaps intersection IDs in roadnet.json and edge IDs in flow.json
using LocationID.xlsx mapping for CoLight training.
"""

import json
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_intersection_mapping() -> dict:
    """Load intersection mapping from LocationID.xlsx."""
    mapping = {}
    excel_path = Path(__file__).parent / "LocationID.xlsx"
    logger.info(f"Looking for LocationID.xlsx at: {excel_path}")
    if excel_path.exists():
        df = pd.read_excel(excel_path)
        for _, row in df.iterrows():
            location_name = str(row.get("LocationName", "")).strip()
            rename_id = str(row.get("RenameLocationID", "")).strip()
            network_id = str(row.get("Network ID", "")).strip()
            # Use Network ID as the cluster ID to search for in roadnet
            # Use RenameLocationID as the new descriptive name
            if location_name and network_id:
                mapping[location_name] = {
                    "cluster_id": network_id,  # The ID to search for in roadnet
                    "new_name": rename_id  # The new name to remap to
                }
                logger.info(f"Mapping: {location_name} -> cluster_id={network_id}, new_name={rename_id}")
        logger.info(f"Loaded intersection mapping for {len(mapping)} locations")
    else:
        logger.error(f"LocationID.xlsx not found at {excel_path}")
    return mapping

def remap_roadnet_intersections(roadnet_data: dict, intersection_mapping: dict) -> dict:
    """
    Remap intersection IDs in roadnet.json from numeric IDs to descriptive names.
    
    Args:
        roadnet_data: Original roadnet.json data
        intersection_mapping: Mapping from LocationID.xlsx
        
    Returns:
        Remapped roadnet.json data
    """
    # Build reverse mapping: numeric_id -> descriptive_name
    id_to_name = {}
    for name, data in intersection_mapping.items():
        cluster_id = data.get("cluster_id", "").strip()
        new_name = data.get("new_name", "").strip()
        if cluster_id and new_name:
            id_to_name[cluster_id] = new_name
    
    logger.info(f"Built ID to name mapping with {len(id_to_name)} entries")
    
    # Log all intersection IDs in roadnet for debugging
    roadnet_ids = [i.get("id", "") for i in roadnet_data.get("intersections", [])]
    logger.info(f"Roadnet contains {len(roadnet_ids)} intersections")
    logger.info(f"Sample roadnet IDs: {roadnet_ids[:10]}")
    
    # Check which IDs from mapping exist in roadnet
    for cluster_id in id_to_name.keys():
        if cluster_id in roadnet_ids:
            logger.info(f"✓ Found matching ID: {cluster_id} -> {id_to_name[cluster_id]}")
        else:
            logger.info(f"✗ ID not in roadnet: {cluster_id}")
    
    # Remap intersections
    remapped_count = 0
    for intersection in roadnet_data.get("intersections", []):
        old_id = intersection.get("id", "").strip()
        if old_id in id_to_name:
            new_id = id_to_name[old_id]
            intersection["id"] = new_id
            remapped_count += 1
            logger.info(f"Remapped intersection: {old_id} -> {new_id}")
    
    # Remap road links (from/to fields)
    for road in roadnet_data.get("road_links", []):
        if "from" in road and road["from"] in id_to_name:
            road["from"] = id_to_name[road["from"]]
        if "to" in road and road["to"] in id_to_name:
            road["to"] = id_to_name[road["to"]]
    
    logger.info(f"Remapped {remapped_count} intersections in roadnet.json")
    return roadnet_data

def build_edge_mapping_from_roadnet(roadnet_data: dict) -> dict:
    """
    Build edge ID mapping from roadnet.json.
    
    Returns:
        Dictionary mapping various edge ID formats to canonical roadnet IDs
    """
    mapping = {}
    road_ids = set()
    
    # CityFlow uses "road_links" not "roads"
    for road in roadnet_data.get("road_links", []):
        cityflow_id = road.get("id", "")
        road_ids.add(cityflow_id)
        
        # Map base ID without _0 suffix
        if cityflow_id.endswith("_0"):
            base_id = cityflow_id[:-2]
            mapping[base_id] = cityflow_id
        
        # Map ID without # suffix (for SUMO-style IDs like -134726880#1_0)
        if "#" in cityflow_id:
            base_parts = cityflow_id.split("#")
            if len(base_parts) > 1:
                base_id = base_parts[0]
                mapping[base_id] = cityflow_id
                # Also map with _0 suffix if base doesn't have it
                if not base_id.endswith("_0"):
                    mapping[base_id + "_0"] = cityflow_id
    
    logger.info(f"Built edge mapping with {len(mapping)} entries")
    logger.info(f"Sample road IDs: {list(road_ids)[:10]}")
    logger.info(f"Sample mapping entries: {list(mapping.items())[:10]}")
    return mapping

def remap_flow_edges(flow_data: dict, edge_mapping: dict) -> dict:
    """
    Remap edge IDs in flow.json using edge mapping from roadnet.
    Also converts space-separated route strings to arrays.
    
    Args:
        flow_data: Original flow.json data
        edge_mapping: Edge ID mapping from roadnet
        
    Returns:
        Remapped flow.json data
    """
    remapped_count = 0
    
    for vehicle in flow_data.get("vehicles", []):
        route = vehicle.get("route", "")
        
        # Handle both string and array formats
        if isinstance(route, str):
            # Split space-separated string into array
            edge_ids = route.split()
        elif isinstance(route, list):
            edge_ids = route
        else:
            continue
        
        # Remap each edge ID
        remapped_route = []
        for edge_id in edge_ids:
            if edge_id in edge_mapping:
                old_id = edge_id
                edge_id = edge_mapping[edge_id]
                remapped_count += 1
                if remapped_count <= 10:  # Log first 10 remappings
                    logger.info(f"Remapped edge: {old_id} -> {edge_id}")
            remapped_route.append(edge_id)
        
        # Update route as array (Jinan-style)
        vehicle["route"] = remapped_route
    
    logger.info(f"Remapped {remapped_count} edge IDs in flow.json")
    return flow_data

def main():
    """Main remapping process."""
    logger.info("Starting ID remapping process...")
    
    # Get script directory
    script_dir = Path(__file__).parent
    
    # Load intersection mapping
    intersection_mapping = load_intersection_mapping()
    if not intersection_mapping:
        logger.error("No intersection mapping found. Exiting.")
        return
    
    # Load roadnet.json from cityflow_output directory
    roadnet_path = script_dir.parent / "roadnet.json"
    logger.info(f"Looking for roadnet.json at: {roadnet_path}")
    if not roadnet_path.exists():
        logger.error(f"roadnet.json not found at {roadnet_path}")
        return
    
    with open(roadnet_path, 'r') as f:
        roadnet_data = json.load(f)
    
    logger.info(f"Loaded roadnet.json with {len(roadnet_data.get('intersections', []))} intersections")
    
    # Remap roadnet intersections
    remapped_roadnet = remap_roadnet_intersections(roadnet_data, intersection_mapping)
    
    # Save remapped roadnet
    output_roadnet_path = script_dir / "roadnet_remapped.json"
    with open(output_roadnet_path, 'w') as f:
        json.dump(remapped_roadnet, f, indent=2)
    logger.info(f"Saved remapped roadnet to {output_roadnet_path}")
    
    # Build edge mapping from remapped roadnet
    edge_mapping = build_edge_mapping_from_roadnet(remapped_roadnet)
    
    # Load flow.json from cityflow_output directory
    flow_path = script_dir.parent / "flow.json"
    logger.info(f"Looking for flow.json at: {flow_path}")
    if flow_path.exists():
        with open(flow_path, 'r') as f:
            flow_data = json.load(f)
        
        logger.info(f"Loaded flow.json with {len(flow_data.get('vehicles', []))} vehicles")
        
        # Remap flow edges
        remapped_flow = remap_flow_edges(flow_data, edge_mapping)
        
        # Save remapped flow
        output_flow_path = script_dir / "flow_remapped.json"
        with open(output_flow_path, 'w') as f:
            json.dump(remapped_flow, f, indent=2)
        logger.info(f"Saved remapped flow to {output_flow_path}")
    else:
        logger.warning(f"flow.json not found at {flow_path}")
    
    logger.info("ID remapping completed successfully!")

if __name__ == "__main__":
    main()
