"""
GUI Integration - GPU Status for User Interface

Provides GPU monitoring components for integration with
GUI frameworks (PyQt, Tkinter, etc.).
"""

from typing import Dict, Optional, Callable
from dataclasses import dataclass
import threading
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class GPUStatus:
    """GPU status information for UI display."""

    device_name: str
    memory_total_gb: float
    memory_used_gb: float
    memory_free_gb: float
    utilization_percent: float
    temperature_celsius: Optional[float]
    power_watts: Optional[float]
    is_healthy: bool
    warning_message: Optional[str]


@dataclass
class SystemStatus:
    """Overall system status for UI."""

    device: str  # "GPU: NVIDIA RTX 3080" or "CPU"
    gpu_status: Optional[GPUStatus]
    cpu_memory_percent: float
    cpu_memory_used_gb: float
    cpu_memory_total_gb: float
    batch_size: int
    model_tier: str
    is_processing: bool
    processing_message: str


class GPUStatusManager:
    """Manages GPU status for GUI integration."""

    def __init__(self, update_interval: float = 1.0):
        self.update_interval = update_interval
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._callbacks: Dict[str, Callable] = {}

        # Current status
        self._current_status: Optional[SystemStatus] = None
        self._lock = threading.Lock()

    def start_monitoring(self) -> None:
        """Start background GPU monitoring."""
        if self._monitoring:
            return

        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

        logger.info("GUI GPU monitoring started")

    def stop_monitoring(self) -> None:
        """Stop background monitoring."""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)

        logger.info("GUI GPU monitoring stopped")

    def add_status_callback(self, callback: Callable[[SystemStatus], None]) -> None:
        """Add callback for status updates."""
        self._callbacks["status"] = callback

    def add_warning_callback(self, callback: Callable[[str], None]) -> None:
        """Add callback for warnings."""
        self._callbacks["warning"] = callback

    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        while self._monitoring:
            try:
                status = self.get_current_status()

                with self._lock:
                    self._current_status = status

                # Execute callbacks
                if "status" in self._callbacks:
                    try:
                        self._callbacks["status"](status)
                    except Exception as e:
                        logger.warning(f"Status callback error: {e}")

                # Check for warnings
                if status.gpu_status and not status.gpu_status.is_healthy:
                    if "warning" in self._callbacks:
                        try:
                            self._callbacks["warning"](
                                status.gpu_status.warning_message
                            )
                        except Exception as e:
                            logger.warning(f"Warning callback error: {e}")

                time.sleep(self.update_interval)

            except Exception as e:
                logger.error(f"GPU monitoring error: {e}")
                time.sleep(2.0)

    def get_current_status(self) -> SystemStatus:
        """Get current system status."""
        from .device_manager import get_device_manager
        from .memory_monitor import get_batch_manager

        device_manager = get_device_manager()
        batch_manager = get_batch_manager()

        # Get device info
        device = device_manager.preferred_device
        capabilities = device_manager.get_device_capabilities()

        # Get GPU status
        gpu_status = None
        if device.startswith("cuda"):
            memory_info = device_manager.get_memory_info()
            gpu = memory_info.get(device, {})

            if gpu:
                gpu_status = GPUStatus(
                    device_name=capabilities["gpu_memory"]
                    .get(0, {})
                    .get("name", "Unknown"),
                    memory_total_gb=gpu["total"] / (1024**3),
                    memory_used_gb=gpu["allocated"] / (1024**3),
                    memory_free_gb=gpu["free"] / (1024**3),
                    utilization_percent=gpu["utilization"],
                    temperature_celsius=None,  # Requires nvidia-ml-py
                    power_watts=None,  # Requires nvidia-ml-py
                    is_healthy=gpu["utilization"] < 95,
                    warning_message=self._get_warning_message(gpu),
                )

        # Get CPU memory
        memory_info = device_manager.get_memory_info()
        cpu = memory_info.get("cpu", {})

        # Get batch info
        batch_info = batch_manager.get_performance_metrics()

        return SystemStatus(
            device=self._format_device_string(capabilities),
            gpu_status=gpu_status,
            cpu_memory_percent=cpu.get("percent", 0),
            cpu_memory_used_gb=cpu.get("used", 0) / (1024**3),
            cpu_memory_total_gb=cpu.get("total", 0) / (1024**3),
            batch_size=batch_info.get("current_batch_gpu", 0),
            model_tier="high",  # Would come from model loader
            is_processing=False,
            processing_message="",
        )

    def _format_device_string(self, capabilities: Dict) -> str:
        """Format device string for UI."""
        if capabilities["cuda_available"]:
            gpu_info = next(iter(capabilities["gpu_memory"].values()))
            return f"GPU: {gpu_info['name']}"
        else:
            return f"CPU: {capabilities['cpu_count']} cores"

    def _get_warning_message(self, gpu: Dict) -> Optional[str]:
        """Generate warning message based on GPU state."""
        util = gpu["utilization"]

        if util > 95:
            return "GPU memory critical! Processing may fail."
        elif util > 85:
            return "GPU memory high. Consider reducing batch size."
        elif util > 70:
            return "GPU memory elevated. Monitoring active."

        return None

    def get_gpu_status_text(self) -> str:
        """Get formatted GPU status text for simple UI."""
        status = self.get_current_status()

        if status.gpu_status:
            gpu = status.gpu_status
            return (
                f"{gpu.device_name}\n"
                f"Memory: {gpu.memory_used_gb:.1f}/{gpu.memory_total_gb:.1f} GB "
                f"({gpu.utilization_percent:.1f}%)\n"
                f"Free: {gpu.memory_free_gb:.1f} GB"
            )
        else:
            return f"CPU Mode\nCores: {status.cpu_memory_percent:.1f}% used"

    def get_status_indicator(self) -> str:
        """Get status indicator (color) for UI."""
        status = self.get_current_status()

        if status.gpu_status:
            util = status.gpu_status.utilization_percent

            if util > 95:
                return "red"  # Critical
            elif util > 85:
                return "orange"  # Warning
            elif util > 70:
                return "yellow"  # Moderate
            else:
                return "green"  # Good
        else:
            # CPU mode
            if status.cpu_memory_percent > 90:
                return "orange"
            return "green"


class ProgressTracker:
    """Track processing progress for GUI."""

    def __init__(self):
        self.current_item = 0
        self.total_items = 0
        self.current_message = ""
        self.percent_complete = 0.0
        self.eta_seconds = 0.0
        self._callbacks: Optional[Callable] = None
        self._start_time: Optional[float] = None

    def start(self, total_items: int, message: str = "Processing") -> None:
        """Start progress tracking."""
        self.current_item = 0
        self.total_items = total_items
        self.current_message = message
        self.percent_complete = 0.0
        self._start_time = time.time()

    def update(self, current_item: int, message: Optional[str] = None) -> None:
        """Update progress."""
        self.current_item = current_item
        if message:
            self.current_message = message

        if self.total_items > 0:
            self.percent_complete = (current_item / self.total_items) * 100

            # Calculate ETA
            if self._start_time and current_item > 0:
                elapsed = time.time() - self._start_time
                if elapsed > 0:
                    items_per_second = current_item / elapsed
                    remaining_items = self.total_items - current_item
                    self.eta_seconds = (
                        remaining_items / items_per_second if items_per_second > 0 else 0
                    )

        # Execute callback
        if self._callbacks:
            try:
                self._callbacks(self.get_progress_dict())
            except Exception as e:
                logger.warning(f"Progress callback error: {e}")

    def set_callback(self, callback: Callable) -> None:
        """Set progress callback."""
        self._callbacks = callback

    def get_progress_dict(self) -> Dict:
        """Get progress as dictionary."""
        return {
            "current": self.current_item,
            "total": self.total_items,
            "percent": self.percent_complete,
            "message": self.current_message,
            "eta_seconds": self.eta_seconds,
        }

    def get_eta_formatted(self) -> str:
        """Get formatted ETA string."""
        if self.eta_seconds <= 0:
            return ""

        if self.eta_seconds < 60:
            return f"{self.eta_seconds:.0f}s"
        elif self.eta_seconds < 3600:
            return f"{self.eta_seconds / 60:.1f}min"
        else:
            return f"{self.eta_seconds / 3600:.1f}h"

    def is_complete(self) -> bool:
        """Check if progress is complete."""
        return self.current_item >= self.total_items


# Global instances
_gpu_status_manager: Optional[GPUStatusManager] = None
_progress_tracker: Optional[ProgressTracker] = None


def get_gpu_status_manager() -> GPUStatusManager:
    """Get global GPU status manager."""
    global _gpu_status_manager
    if _gpu_status_manager is None:
        _gpu_status_manager = GPUStatusManager()
    return _gpu_status_manager


def get_progress_tracker() -> ProgressTracker:
    """Get global progress tracker."""
    global _progress_tracker
    if _progress_tracker is None:
        _progress_tracker = ProgressTracker()
    return _progress_tracker
