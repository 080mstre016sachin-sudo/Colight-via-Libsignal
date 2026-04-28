"""
Fixed automatic upload of SignalOptimizationViaColight project to NotebookLM.
This script will create a new notebook and upload all project files without user interaction.
"""

import asyncio
import os
import sys
from pathlib import Path
import logging
from typing import List

# Add the virtual environment path to ensure we can import notebooklm
sys.path.insert(0, r"C:\Users\gupta\SignalOptimizationViaColight\venv\Lib\site-packages")

try:
    from notebooklm import NotebookLMClient
except ImportError:
    print("Error: notebooklm package not found. Please ensure it's installed correctly.")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NotebookLMUploader:
    """Upload SignalOptimizationViaColight project to NotebookLM."""
    
    def __init__(self, project_dir: str = None):
        if project_dir is None:
            self.project_dir = Path.cwd()
        else:
            self.project_dir = Path(project_dir)
        
        # Files to upload (excluding virtual environment and temporary files)
        self.files_to_upload = self._get_files_to_upload()
        
    def _get_files_to_upload(self) -> List[Path]:
        """Get list of files to upload, excluding unnecessary files."""
        files_to_upload = []
        
        # Define file extensions to include
        include_extensions = {'.py', '.md', '.txt', '.json', '.xml', '.csv', '.xlsx', '.bat', '.sh'}
        
        # Define directories to exclude
        exclude_dirs = {'venv', '__pycache__', '.git', 'node_modules', 'notebooklm-py-main', 'CityFlow'}
        
        for file_path in self.project_dir.rglob('*'):
            # Skip directories
            if file_path.is_dir():
                continue
            
            # Skip excluded directories
            if any(exclude_dir in file_path.parts for exclude_dir in exclude_dirs):
                continue
            
            # Skip hidden files
            if file_path.name.startswith('.'):
                continue
            
            # Include only specific file types
            if file_path.suffix.lower() in include_extensions:
                files_to_upload.append(file_path)
        
        return sorted(files_to_upload)
    
    async def create_notebook_and_upload(self):
        """Create a new notebook and upload all project files."""
        try:
            # Initialize client (this will handle authentication)
            client = await NotebookLMClient.from_storage()
            
            async with client:
                logger.info("Successfully connected to NotebookLM")
                
                # Create a new notebook
                notebook_name = "Signal Optimization via CoLight - Complete Project"
                notebook_description = """
                Complete implementation of Signal Optimization via CoLight for Kandevtasthan-Pulchowk corridor.
                
                Features:
                - CoLight GAT implementation with 8-head attention
                - RTX 4050 GPU acceleration
                - Video data integration
                - Multi-tab Streamlit interface
                - Thesis-ready reporting
                - Hardware-accelerated reinforcement learning
                
                This project implements the specific CoLight research architecture for traffic signal optimization.
                
                Project Structure:
                - app.py: Main Streamlit application with 4 tabs
                - modules/device_manager.py: GPU detection and RTX 4050 optimization
                - scripts/: SUMO to CityFlow conversion and CoLight adaptation
                - requirements.txt: All dependencies including PyTorch CUDA
                - setup.py: Environment setup script
                - README.md: Complete documentation
                - run.bat: Windows launcher script
                
                Technical Implementation:
                - Hardware-accelerated device management for RTX 4050
                - CoLight GAT architecture with 8 attention heads
                - Minimum Pressure reward function from research
                - Video-calibrated state initialization
                - Multi-tab Streamlit interface for training, validation, testing, and benchmarking
                - Thesis-ready Excel export functionality
                """
                
                logger.info(f"Creating notebook: {notebook_name}")
                notebook = await client.notebooks.create(
                    name=notebook_name,
                    description=notebook_description
                )
                
                notebook_id = notebook.id
                logger.info(f"Created notebook with ID: {notebook_id}")
                
                # Upload files
                uploaded_files = []
                failed_files = []
                
                for file_path in self.files_to_upload:
                    try:
                        logger.info(f"Uploading: {file_path.name}")
                        
                        # Add file as source
                        source = await client.sources.add_file(notebook_id, str(file_path))
                        uploaded_files.append(file_path.name)
                        
                        # Small delay to avoid rate limiting
                        await asyncio.sleep(0.5)
                        
                    except Exception as e:
                        logger.error(f"Failed to upload {file_path.name}: {e}")
                        failed_files.append((file_path.name, str(e)))
                
                # Print summary
                logger.info(f"\\n=== Upload Summary ===")
                logger.info(f"Total files to upload: {len(self.files_to_upload)}")
                logger.info(f"Successfully uploaded: {len(uploaded_files)}")
                logger.info(f"Failed uploads: {len(failed_files)}")
                
                if uploaded_files:
                    logger.info(f"\\nSuccessfully uploaded files:")
                    for filename in uploaded_files:
                        logger.info(f"  ✓ {filename}")
                
                if failed_files:
                    logger.info(f"\\nFailed uploads:")
                    for filename, error in failed_files:
                        logger.info(f"  ✗ {filename}: {error}")
                
                # Print notebook access information
                logger.info(f"\\n=== Notebook Information ===")
                logger.info(f"Notebook Name: {notebook_name}")
                logger.info(f"Notebook ID: {notebook_id}")
                logger.info(f"You can access this notebook in your NotebookLM web interface")
                
                return notebook_id, uploaded_files, failed_files
                
        except Exception as e:
            logger.error(f"Error during upload process: {e}")
            raise
    
    def print_file_list(self):
        """Print the list of files that will be uploaded."""
        print(f"Files to upload ({len(self.files_to_upload)}):")
        for file_path in self.files_to_upload:
            relative_path = file_path.relative_to(self.project_dir)
            print(f"  {relative_path}")

async def main():
    """Main upload function."""
    print("=== Signal Optimization via CoLight - NotebookLM Upload ===")
    print()
    
    # Initialize uploader
    uploader = NotebookLMUploader()
    
    # Show files to be uploaded
    uploader.print_file_list()
    print()
    
    print("Proceeding with automatic upload to NotebookLM...")
    print("Note: You may need to authenticate with Google if this is your first time using NotebookLM.")
    print()
    
    try:
        notebook_id, uploaded_files, failed_files = await uploader.create_notebook_and_upload()
        
        print(f"\\n✅ Upload completed!")
        print(f"Notebook ID: {notebook_id}")
        print(f"Files uploaded: {len(uploaded_files)}")
        
        if failed_files:
            print(f"Files failed: {len(failed_files)}")
        
        print(f"\\nYou can now access your Signal Optimization via CoLight project in NotebookLM!")
        
    except Exception as e:
        print(f"\\n❌ Upload failed: {e}")
        logger.error(f"Upload error: {e}")

if __name__ == "__main__":
    asyncio.run(main())
