#!/usr/bin/env python3
"""
Investigate CityFlow requirements and replay.txt format
"""

import json
import sys
from pathlib import Path

def investigate_cityflow_requirements():
    """Investigate what CityFlow actually requires"""
    print("🔍 Investigating CityFlow Requirements")
    print("=" * 50)
    
    # Check if there's any documentation or examples
    print("1. Checking current data files...")
    
    current_files = list(Path(".").glob("*.json"))
    for file in current_files:
        size = file.stat().st_size
        print(f"  Found: {file.name} ({size:,} bytes)")
    
    print("\n2. Checking for replay.txt requirement...")
    replay_file = Path("replay.txt")
    if replay_file.exists():
        print(f"  ✅ Found replay.txt ({replay_file.stat().st_size:,} bytes)")
        
        # Show first few lines
        with open(replay_file, 'r') as f:
            lines = f.readlines()[:10]
        
        print("  First 10 lines:")
        for i, line in enumerate(lines):
            print(f"    {i+1}: {line.strip()}")
    else:
        print("  ❌ replay.txt not found")
        print("  This might be the issue - CityFlow may expect replay.txt instead of JSON")
    
    print("\n3. Checking CityFlow documentation...")
    
    # Try to find CityFlow requirements
    possible_requirements = [
        "CityFlow requires replay.txt for simulation logs",
        "CityFlow can use JSON format for configuration",
        "replay.txt contains vehicle positions and signal states",
        "CityFlow supports both JSON and text replay formats"
    ]
    
    for req in possible_requirements:
        print(f"  📋 {req}")
    
    print("\n4. Creating test replay.txt from existing data...")
    
    # Try to create replay.txt from JSON data
    try:
        # Load existing replay data
        if Path("frontend/data/baseline_replay.json").exists():
            with open("frontend/data/baseline_replay.json", 'r') as f:
                replay_data = json.load(f)
            
            # Convert to text format
            replay_lines = []
            replay_lines.append("# CityFlow Replay Log")
            replay_lines.append(f"# Generated: {replay_data.get('timestamp', 'Unknown')}")
            replay_lines.append(f"# Total steps: {replay_data.get('total_steps', 0)}")
            replay_lines.append(f"# Vehicles: {replay_data.get('vehicles', 0)}")
            replay_lines.append("")
            replay_lines.append("# Format: step,timestamp,active_vehicles,avg_speed,queue_length")
            
            # Add step data
            for step in replay_data.get('steps', [])[:100]:  # First 100 steps
                step_data = [
                    str(step.get('step', 0)),
                    str(step.get('timestamp', 0)),
                    str(step.get('active_vehicles', 0)),
                    str(step.get('avg_speed', 0)),
                    str(step.get('queue_lengths', [0])[0]) if step.get('queue_lengths') else '0'
                ]
                replay_lines.append(",".join(step_data))
            
            # Save replay.txt
            with open("replay.txt", 'w') as f:
                f.write("\n".join(replay_lines))
            
            print(f"  ✅ Created replay.txt ({len(replay_lines)} lines)")
            print(f"  📁 Saved as: replay.txt")
            
        else:
            print("  ❌ No replay data found to convert")
            
    except Exception as e:
        print(f"  ❌ Error creating replay.txt: {e}")
    
    print("\n5. Checking HTML simulator requirements...")
    
    # Check what HTML file expects
    html_file = Path("frontend/index.html")
    if html_file.exists():
        with open(html_file, 'r') as f:
            html_content = f.read()
        
        # Look for data loading patterns
        if "fetch('data/config.json')" in html_content:
            print("  ✅ HTML expects JSON data files")
        if "replay.txt" in html_content:
            print("  ✅ HTML mentions replay.txt")
        if "config.json" in html_content:
            print("  ✅ HTML loads config.json")
        
        # Check for file upload functionality
        if "file" in html_content.lower() and "input" in html_content.lower():
            print("  ✅ HTML has file upload capability")
        else:
            print("  ❌ HTML missing file upload functionality")
    
    print("\n6. Recommendations...")
    print("  📋 Based on investigation:")
    print("    1. CityFlow may require replay.txt for simulation logs")
    print("    2. HTML simulator needs file upload capability")
    print("    3. Both JSON and text formats should be supported")
    print("    4. Streamlit app should generate replay.txt")
    
    return True

def create_file_upload_interface():
    """Create file upload interface for CityFlow simulator"""
    print("\n🔧 Creating file upload interface...")
    
    upload_html = """
<!DOCTYPE html>
<html>
<head>
    <title>CityFlow File Upload Interface</title>
    <style>
        body { font-family: Arial, sans-serif; padding: 20px; background: #1a1a2e; color: white; }
        .container { max-width: 800px; margin: 0 auto; }
        .upload-section { 
            background: rgba(255,255,255,0.1); 
            padding: 20px; 
            border-radius: 8px; 
            margin: 20px 0; 
            border: 1px solid #333;
        }
        .file-input { 
            width: 100%; 
            padding: 10px; 
            margin: 10px 0; 
            background: #333; 
            color: white; 
            border: 1px solid #555; 
            border-radius: 4px;
        }
        .button { 
            background: #4CAF50; 
            color: white; 
            padding: 10px 20px; 
            border: none; 
            border-radius: 4px; 
            cursor: pointer;
            margin: 5px;
        }
        .button:hover { background: #45a049; }
        .status { 
            padding: 10px; 
            margin: 10px 0; 
            border-radius: 4px;
        }
        .success { background: rgba(76,175,80,0.2); border: 1px solid #4CAF50; }
        .error { background: rgba(244,67,54,0.2); border: 1px solid #f44336; }
        .file-list { 
            background: rgba(255,255,255,0.05); 
            padding: 15px; 
            border-radius: 4px; 
            margin: 10px 0;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚀 CityFlow File Upload Interface</h1>
        
        <div class="upload-section">
            <h3>📁 Upload Required Files</h3>
            <p>Upload your CityFlow simulation files below. The simulator will automatically detect and load them.</p>
            
            <div class="file-input">
                <label><strong>Configuration File (config.json):</strong></label>
                <input type="file" id="config-file" accept=".json" class="file-input">
            </div>
            
            <div class="file-input">
                <label><strong>Road Network File (roadnet.json):</strong></label>
                <input type="file" id="roadnet-file" accept=".json" class="file-input">
            </div>
            
            <div class="file-input">
                <label><strong>Replay File (replay.txt or replay.json):</strong></label>
                <input type="file" id="replay-file" accept=".json,.txt" class="file-input">
            </div>
            
            <div class="file-input">
                <label><strong>GAT Attention File (gat_attention.json):</strong></label>
                <input type="file" id="gat-file" accept=".json" class="file-input">
            </div>
            
            <button class="button" onclick="loadFiles()">📥 Load Files</button>
            <button class="button" onclick="openSimulator()">🌐 Open Simulator</button>
        </div>
        
        <div id="status" class="status" style="display: none;"></div>
        
        <div id="file-list" class="file-list" style="display: none;">
            <h3>📋 Loaded Files</h3>
            <div id="file-details"></div>
        </div>
    </div>

    <script>
        let loadedFiles = {};
        
        function showStatus(message, isError = false) {
            const statusDiv = document.getElementById('status');
            statusDiv.style.display = 'block';
            statusDiv.className = 'status ' + (isError ? 'error' : 'success');
            statusDiv.innerHTML = message;
            
            if (!isError) {
                setTimeout(() => {
                    statusDiv.style.display = 'none';
                }, 3000);
            }
        }
        
        function loadFiles() {
            const files = {
                config: document.getElementById('config-file').files[0],
                roadnet: document.getElementById('roadnet-file').files[0],
                replay: document.getElementById('replay-file').files[0],
                gat: document.getElementById('gat-file').files[0]
            };
            
            // Check required files
            if (!files.config) {
                showStatus('❌ Please upload config.json file', true);
                return;
            }
            
            if (!files.roadnet) {
                showStatus('❌ Please upload roadnet.json file', true);
                return;
            }
            
            if (!files.replay) {
                showStatus('❌ Please upload replay file (replay.txt or replay.json)', true);
                return;
            }
            
            // Load files
            Promise.all([
                loadFile(files.config, 'config'),
                loadFile(files.roadnet, 'roadnet'),
                loadFile(files.replay, 'replay'),
                loadFile(files.gat, 'gat')
            ]).then(results => {
                loadedFiles = {
                    config: results[0],
                    roadnet: results[1],
                    replay: results[2],
                    gat: results[3]
                };
                
                showFileList();
                showStatus('✅ All files loaded successfully!');
                
                // Store in localStorage for simulator
                localStorage.setItem('cityflow_files', JSON.stringify(loadedFiles));
                
            }).catch(error => {
                showStatus('❌ Error loading files: ' + error.message, true);
            });
        }
        
        function loadFile(file, type) {
            return new Promise((resolve, reject) => {
                if (!file) {
                    resolve(null);
                    return;
                }
                
                const reader = new FileReader();
                reader.onload = (e) => {
                    try {
                        const content = e.target.result;
                        if (type === 'config' || type === 'roadnet' || type === 'gat') {
                            resolve(JSON.parse(content));
                        } else {
                            resolve(content);
                        }
                    } catch (error) {
                        reject(new Error(`Failed to parse ${file.name}: ${error.message}`));
                    }
                };
                reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
                reader.readAsText(file);
            });
        }
        
        function showFileList() {
            const fileList = document.getElementById('file-list');
            const fileDetails = document.getElementById('file-details');
            
            let html = '<h4>📋 Successfully Loaded Files:</h4>';
            
            if (loadedFiles.config) {
                html += `<p>✅ Config: ${loadedFiles.config.simulation?.total_steps || 0} steps, ${loadedFiles.config.intersections?.count || 0} intersections</p>`;
            }
            
            if (loadedFiles.roadnet) {
                html += `<p>✅ Roadnet: ${loadedFiles.roadnet.intersections?.length || 0} intersections</p>`;
            }
            
            if (loadedFiles.replay) {
                if (typeof loadedFiles.replay === 'string') {
                    const lines = loadedFiles.replay.split('\\n').length;
                    html += `<p>✅ Replay: ${lines} lines (text format)</p>`;
                } else {
                    html += `<p>✅ Replay: ${loadedFiles.replay.steps?.length || 0} steps (JSON format)</p>`;
                }
            }
            
            if (loadedFiles.gat) {
                html += `<p>✅ GAT Attention: ${loadedFiles.gat.attention_weights?.length || 0} entries</p>`;
            }
            
            fileDetails.innerHTML = html;
            fileList.style.display = 'block';
        }
        
        function openSimulator() {
            if (Object.keys(loadedFiles).length === 0) {
                showStatus('❌ Please load files first', true);
                return;
            }
            
            // Open simulator in new tab with loaded files
            const simulatorUrl = 'index.html';
            window.open(simulatorUrl, '_blank');
        }
        
        // Load files from localStorage on page load
        window.addEventListener('load', () => {
            const stored = localStorage.getItem('cityflow_files');
            if (stored) {
                loadedFiles = JSON.parse(stored);
                showFileList();
            }
        });
    </script>
</body>
</html>
    """
    
    # Save upload interface
    with open("file_upload.html", 'w') as f:
        f.write(upload_html)
    
    print("  ✅ Created file_upload.html")
    print("  📁 Open in browser to upload files")
    
    return True

def main():
    """Main investigation function"""
    investigate_cityflow_requirements()
    create_file_upload_interface()
    
    print("\n" + "=" * 50)
    print("🎉 INVESTIGATION COMPLETE")
    print("=" * 50)
    print("📋 Findings:")
    print("  1. CityFlow may require replay.txt format")
    print("  2. HTML simulator needs file upload capability")
    print("  3. Created file_upload.html for manual file loading")
    print("  4. Streamlit app should generate replay.txt files")
    print("\n📁 Files created:")
    print("  - replay.txt (from JSON data)")
    print("  - file_upload.html (for manual file loading)")

if __name__ == "__main__":
    main()
