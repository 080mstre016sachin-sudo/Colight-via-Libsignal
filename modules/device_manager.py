import torch
import logging
from typing import Optional, Tuple

class DeviceManager:
    """
    Hardware-accelerated device management for CoLight optimization.
    Prioritizes RTX 4050 GPU for GAT calculations.
    """
    
    def __init__(self):
        self.device = None
        self.device_name = None
        self.is_gpu_available = False
        
    def detect_and_setup_device(self) -> Tuple[torch.device, str, bool]:
        """
        Detect available devices and setup the best one for CoLight.
        Returns: (device, device_name, is_gpu_available)
        """
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            # Try to find RTX 4050 or use first available GPU
            target_device = None
            device_name = "Unknown GPU"
            
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                if "RTX 4050" in gpu_name or "4050" in gpu_name:
                    target_device = i
                    device_name = gpu_name
                    logging.info(f"Found target GPU: {gpu_name}")
                    break
            
            if target_device is None:
                target_device = 0
                device_name = torch.cuda.get_device_name(0)
                logging.info(f"Using default GPU: {device_name}")
            
            self.device = torch.device(f'cuda:{target_device}')
            self.device_name = device_name
            self.is_gpu_available = True
            
            # Setup GPU optimizations
            torch.cuda.set_device(target_device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
        else:
            self.device = torch.device('cpu')
            self.device_name = "CPU"
            self.is_gpu_available = False
            logging.warning("No GPU available, falling back to CPU")
        
        logging.info(f"Device setup complete: {self.device_name} -> {self.device}")
        return self.device, self.device_name, self.is_gpu_available
    
    def get_memory_info(self) -> dict:
        """Get GPU memory information if available."""
        if not self.is_gpu_available:
            return {"available": False}
        
        try:
            allocated = torch.cuda.memory_allocated(self.device)
            cached = torch.cuda.memory_reserved(self.device)
            total = torch.cuda.get_device_properties(self.device).total_memory
            
            return {
                "available": True,
                "allocated_gb": allocated / 1e9,
                "cached_gb": cached / 1e9,
                "total_gb": total / 1e9,
                "free_gb": (total - allocated) / 1e9
            }
        except Exception as e:
            logging.error(f"Error getting memory info: {e}")
            return {"available": False, "error": str(e)}
    
    def clear_cache(self):
        """Clear GPU cache if available."""
        if self.is_gpu_available:
            torch.cuda.empty_cache()
            logging.info("GPU cache cleared")

# Global device manager instance
device_manager = DeviceManager()
