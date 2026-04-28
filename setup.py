"""
Setup script for Signal Optimization via CoLight.
Creates virtual environment and installs all dependencies.
"""

import subprocess
import sys
import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnvironmentSetup:
    """Setup isolated environment for CoLight optimization."""
    
    def __init__(self, project_dir: str = None):
        if project_dir is None:
            self.project_dir = Path.cwd()
        else:
            self.project_dir = Path(project_dir)
        
        self.venv_dir = self.project_dir / "venv"
        self.requirements_file = self.project_dir / "requirements.txt"
        
    def create_virtual_environment(self):
        """Create Python virtual environment."""
        logger.info("Creating virtual environment...")
        
        try:
            # Create virtual environment
            subprocess.run([
                sys.executable, "-m", "venv", str(self.venv_dir)
            ], check=True)
            
            logger.info(f"Virtual environment created: {self.venv_dir}")
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to create virtual environment: {e}")
            return False
    
    def get_venv_python(self):
        """Get path to virtual environment Python executable."""
        if sys.platform == "win32":
            return self.venv_dir / "Scripts" / "python.exe"
        else:
            return self.venv_dir / "bin" / "python"
    
    def get_venv_pip(self):
        """Get path to virtual environment pip executable."""
        if sys.platform == "win32":
            return self.venv_dir / "Scripts" / "pip.exe"
        else:
            return self.venv_dir / "bin" / "pip"
    
    def install_dependencies(self):
        """Install required packages in virtual environment."""
        logger.info("Installing dependencies...")
        
        venv_pip = self.get_venv_pip()
        
        try:
            # Upgrade pip first
            subprocess.run([
                str(venv_pip), "install", "--upgrade", "pip"
            ], check=True)
            
            # Install PyTorch with CUDA support
            logger.info("Installing PyTorch with CUDA support...")
            subprocess.run([
                str(venv_pip), "install", 
                "torch==2.1.2", "torchvision==0.16.2", "torchaudio==2.1.2",
                "--index-url", "https://download.pytorch.org/whl/cu118"
            ], check=True)
            
            # Install other dependencies
            logger.info("Installing remaining dependencies...")
            subprocess.run([
                str(venv_pip), "install", "-r", str(self.requirements_file)
            ], check=True)
            
            logger.info("Dependencies installed successfully")
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to install dependencies: {e}")
            return False
    
    def install_cityflow(self):
        """Install CityFlow traffic simulator."""
        logger.info("Installing CityFlow...")
        
        venv_pip = self.get_venv_pip()
        
        try:
            # CityFlow installation from source (recommended)
            logger.info("Cloning CityFlow repository...")
            subprocess.run([
                "git", "clone", "https://github.com/CityFlow/CityFlow.git",
                str(self.project_dir / "CityFlow")
            ], check=True)
            
            # Install CityFlow
            cityflow_dir = self.project_dir / "CityFlow"
            subprocess.run([
                str(venv_pip), "install", "-e", str(cityflow_dir)
            ], check=True)
            
            logger.info("CityFlow installed successfully")
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to install CityFlow: {e}")
            logger.info("You may need to install CityFlow manually")
            return False
    
    def verify_gpu_support(self):
        """Verify GPU support for PyTorch."""
        logger.info("Verifying GPU support...")
        
        venv_python = self.get_venv_python()
        
        try:
            # Test PyTorch CUDA availability
            result = subprocess.run([
                str(venv_python), "-c",
                "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); "
                "print(f'GPU count: {torch.cuda.device_count()}'); "
                "print(f'GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
            ], capture_output=True, text=True, check=True)
            
            logger.info("GPU verification results:")
            for line in result.stdout.strip().split('\n'):
                logger.info(f"  {line}")
            
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"GPU verification failed: {e}")
            return False
    
    def create_run_script(self):
        """Create run script for the application."""
        logger.info("Creating run script...")
        
        if sys.platform == "win32":
            run_script = self.project_dir / "run.bat"
            script_content = f"""@echo off
echo Starting Signal Optimization via CoLight...
echo Activating virtual environment...
call "{self.venv_dir}\\Scripts\\activate.bat"
echo Running Streamlit application...
streamlit run app.py
pause
"""
        else:
            run_script = self.project_dir / "run.sh"
            script_content = f"""#!/bin/bash
echo "Starting Signal Optimization via CoLight..."
echo "Activating virtual environment..."
source "{self.venv_dir}/bin/activate"
echo "Running Streamlit application..."
streamlit run app.py
"""
        
        with open(run_script, 'w') as f:
            f.write(script_content)
        
        if sys.platform != "win32":
            os.chmod(run_script, 0o755)
        
        logger.info(f"Run script created: {run_script}")
    
    def setup_complete(self):
        """Complete setup process."""
        logger.info("Setup completed successfully!")
        logger.info(f"Project directory: {self.project_dir}")
        logger.info(f"Virtual environment: {self.venv_dir}")
        
        if sys.platform == "win32":
            run_cmd = f"run.bat"
        else:
            run_cmd = "./run.sh"
        
        logger.info(f"To start the application, run: {run_cmd}")
    
    def run_setup(self):
        """Run complete setup process."""
        logger.info("Starting Signal Optimization via CoLight setup...")
        
        steps = [
            ("Creating virtual environment", self.create_virtual_environment),
            ("Installing dependencies", self.install_dependencies),
            ("Installing CityFlow", self.install_cityflow),
            ("Verifying GPU support", self.verify_gpu_support),
            ("Creating run script", self.create_run_script)
        ]
        
        for step_name, step_func in steps:
            logger.info(f"Step: {step_name}")
            success = step_func()
            if not success:
                logger.error(f"Setup failed at step: {step_name}")
                return False
        
        self.setup_complete()
        return True

def main():
    """Main setup function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Setup Signal Optimization via CoLight")
    parser.add_argument("--project_dir", help="Project directory path")
    
    args = parser.parse_args()
    
    setup = EnvironmentSetup(args.project_dir)
    success = setup.run_setup()
    
    if success:
        print("\n✅ Setup completed successfully!")
        print("You can now start the application using the run script.")
    else:
        print("\n❌ Setup failed. Please check the logs above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
