"""
Device Manager - GPU/CPU Detection and Management

Handles device detection, memory monitoring, and provides
optimal device selection for semantic search operations.
"""

import torch
import psutil
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

try:
    import GPUtil

    gpustil_available = True
except ImportError:
    gpustil_available = False
    logger.warning("GPUtil not available, using fallback GPU detection")


class DeviceManager:
    """Manages GPU/CPU device detection and selection."""

    def __init__(self):
        self._gpu_available = False
        self._gpu_count = 0
        self._gpu_memory = {}
        self._cpu_count = psutil.cpu_count()
        self._cpu_memory = psutil.virtual_memory().total
        self._preferred_device = None

        # Device capabilities
        self._supports_amp = False
        self._supports_cuda = False

        self._initialize_device()

    def _initialize_device(self) -> None:
        """Initialize device detection and capabilities."""
        try:
            # Check CUDA availability
            self._supports_cuda = torch.cuda.is_available()

            if self._supports_cuda:
                # Get GPU count and memory
                self._gpu_count = torch.cuda.device_count()
                self._gpu_available = self._gpu_count > 0

                for i in range(self._gpu_count):
                    gpu = torch.cuda.get_device_properties(i)
                    self._gpu_memory[i] = {
                        "total": gpu.total_memory,
                        "name": gpu.name,
                        "major": gpu.major,
                        "minor": gpu.minor,
                    }

                # Check AMP support
                self._supports_amp = hasattr(torch.cuda.amp, "GradScaler")

                logger.info(f"CUDA available: {self._supports_cuda}")
                logger.info(f"GPU count: {self._gpu_count}")
                logger.info(f"GPU memory: {self._gpu_memory}")
                logger.info(f"AMP support: {self._supports_amp}")
            else:
                logger.info("CUDA not available, using CPU")

        except Exception as e:
            logger.warning(f"Device detection error: {e}")
            self._supports_cuda = False
            self._gpu_available = False

    @property
    def preferred_device(self) -> str:
        """Get the preferred device for operations."""
        if self._preferred_device is None:
            self._preferred_device = self.select_preferred_device()
        return self._preferred_device

    def select_preferred_device(self) -> str:
        """Select the optimal device based on availability and performance."""
        if self._supports_cuda and self._gpu_available:
            # Check if we have sufficient GPU memory
            for gpu_id, gpu_info in self._gpu_memory.items():
                # Require at least 2GB VRAM for BAAI/bge-m3 model
                if gpu_info["total"] >= 2 * 1024**3:  # 2GB in bytes
                    return f"cuda:{gpu_id}"

            # If no GPU has sufficient memory, fall back to CPU
            logger.warning("No GPU with sufficient memory found, falling back to CPU")

        return "cpu"

    def get_device_capabilities(self) -> Dict[str, any]:
        """Get detailed device capabilities."""
        return {
            "cuda_available": self._supports_cuda,
            "gpu_count": self._gpu_count,
            "gpu_memory": self._gpu_memory,
            "cpu_count": self._cpu_count,
            "cpu_memory": self._cpu_memory,
            "supports_amp": self._supports_amp,
            "preferred_device": self.preferred_device,
        }

    def get_memory_info(self) -> Dict[str, Dict[str, int]]:
        """Get current memory usage for all devices."""
        memory_info = {}

        if self._supports_cuda and self._gpu_available:
            for i in range(self._gpu_count):
                gpu_memory = torch.cuda.get_device_properties(i).total_memory
                allocated = torch.cuda.memory_allocated(i)
                cached = torch.cuda.memory_reserved(i)
                memory_info[f"cuda:{i}"] = {
                    "total": gpu_memory,
                    "allocated": allocated,
                    "cached": cached,
                    "free": gpu_memory - allocated - cached,
                    "utilization": (allocated / gpu_memory) * 100,
                }

        # CPU memory
        cpu_memory = psutil.virtual_memory()
        memory_info["cpu"] = {
            "total": cpu_memory.total,
            "available": cpu_memory.available,
            "used": cpu_memory.used,
            "percent": cpu_memory.percent,
            "free": cpu_memory.free,
        }

        return memory_info

    def get_optimal_batch_size(self, model_size_mb: int) -> int:
        """Calculate optimal batch size based on available memory."""
        device = self.preferred_device
        memory_info = self.get_memory_info()

        if device.startswith("cuda"):
            # GPU batch sizing
            gpu_id = int(device.split(":")[1])
            gpu = memory_info.get(device, {})

            if not gpu:
                return 8  # Conservative default

            # Calculate available memory for batching
            available_memory = gpu["free"] * 0.8  # Use 80% of available

            # Estimate memory per batch (model + overhead)
            # BAAI/bge-m3 requires ~2.2GB, add 20% overhead
            memory_per_batch = (model_size_mb * 1024 * 1024) * 1.2

            if available_memory > memory_per_batch:
                # Calculate max batch size
                max_batch = int(available_memory / memory_per_batch)
                return min(max_batch, 64)  # Cap at 64 for GPU
            else:
                # Fallback to smaller batch
                return 8
        else:
            # CPU batch sizing - more conservative
            cpu = memory_info.get("cpu", {})
            available_memory = cpu.get("available", 0) * 0.6  # Use 60% of available

            # Estimate memory per batch
            memory_per_batch = (model_size_mb * 1024 * 1024) * 0.5  # CPU needs less

            if available_memory > memory_per_batch:
                max_batch = int(available_memory / memory_per_batch)
                return min(max_batch, 32)  # Cap at 32 for CPU
            else:
                return 4

    def requires_fallback(self, required_memory_mb: int) -> bool:
        """Check if we need to fallback to CPU due to memory constraints."""
        device = self.preferred_device
        memory_info = self.get_memory_info()

        if device.startswith("cuda"):
            gpu_id = int(device.split(":")[1])
            gpu = memory_info.get(device, {})

            if not gpu:
                return True

            # Check if we have enough memory for the model
            required_memory = required_memory_mb * 1024 * 1024  # Convert to bytes
            available_memory = gpu.get("free", 0)

            # Add buffer for operations
            required_memory *= 1.5  # 50% buffer

            return available_memory < required_memory

        return False

    def get_device_str(self) -> str:
        """Get human-readable device description."""
        capabilities = self.get_device_capabilities()

        if capabilities["cuda_available"]:
            gpu_info = next(iter(capabilities["gpu_memory"].values()))
            return f"GPU: {gpu_info['name']} ({capabilities['gpu_count']}x) | CPU: {capabilities['cpu_count']}x"
        else:
            return f"CPU: {capabilities['cpu_count']}x | Memory: {capabilities['cpu_memory'] / (1024**3):.1f}GB"


class GPUMemoryMonitor:
    """Monitors GPU memory usage in real-time."""

    def __init__(self, update_interval: float = 1.0):
        self.update_interval = update_interval
        self.memory_history = []
        self.utilization_history = []

    def get_current_usage(self) -> Dict[str, any]:
        """Get current GPU memory usage."""
        if not torch.cuda.is_available():
            return {"error": "CUDA not available"}

        memory_info = {}
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i)
            cached = torch.cuda.memory_reserved(i)
            total = torch.cuda.get_device_properties(i).total_memory

            memory_info[f"cuda:{i}"] = {
                "allocated": allocated,
                "cached": cached,
                "total": total,
                "free": total - allocated - cached,
                "utilization": (allocated / total) * 100,
            }

        return memory_info

    def get_average_utilization(self, window_size: int = 10) -> float:
        """Get average GPU utilization over a time window."""
        if not self.utilization_history:
            return 0.0

        recent_utilization = self.utilization_history[-window_size:]
        return sum(recent_utilization) / len(recent_utilization)

    def log_memory_usage(self, operation: str = "") -> None:
        """Log current memory usage with operation context."""
        usage = self.get_current_usage()

        for device, info in usage.items():
            logger.info(
                f"Memory usage - {device}: "
                f"Allocated: {info['allocated'] / (1024**3):.2f}GB, "
                f"Cached: {info['cached'] / (1024**3):.2f}GB, "
                f"Free: {info['free'] / (1024**3):.2f}GB, "
                f"Utilization: {info['utilization']:.1f}%"
            )

        if operation:
            logger.info(f"Operation: {operation}")


class MemoryAwareDeviceSelector:
    """Selects device based on memory availability and model requirements."""

    def __init__(self, device_manager: DeviceManager):
        self.device_manager = device_manager

    def select_device_for_model(self, model_size_mb: int) -> str:
        """Select optimal device for a given model size."""
        # Check if we need to fallback to CPU
        if self.device_manager.requires_fallback(model_size_mb):
            logger.warning(
                f"Insufficient GPU memory for {model_size_mb}MB model, falling back to CPU"
            )
            return "cpu"

        # Otherwise use preferred device
        return self.device_manager.preferred_device

    def get_batch_size_recommendation(self, model_size_mb: int) -> Tuple[int, str]:
        """Get batch size recommendation with device suggestion."""
        device = self.select_device_for_model(model_size_mb)
        batch_size = self.device_manager.get_optimal_batch_size(model_size_mb)

        return batch_size, device


# Global device manager instance
_global_device_manager = None


def get_device_manager() -> DeviceManager:
    """Get global device manager instance."""
    global _global_device_manager
    if _global_device_manager is None:
        _global_device_manager = DeviceManager()
    return _global_device_manager


def get_memory_monitor() -> GPUMemoryMonitor:
    """Get global memory monitor instance."""
    return GPUMemoryMonitor()
