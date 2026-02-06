"""
Memory Monitor - Real-time GPU and CPU Memory Tracking

Provides comprehensive memory monitoring for both GPU and CPU,
with OOM detection, adaptive batch sizing, and performance metrics.
"""

import torch
import psutil
import threading
import time
from typing import Dict, Optional, List, Callable
from dataclasses import dataclass, field
from collections import deque
import logging

logger = logging.getLogger(__name__)


@dataclass
class MemorySnapshot:
    """Memory state at a point in time."""

    timestamp: float
    device: str
    allocated: int
    cached: int
    total: int
    free: int
    utilization_percent: float

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "device": self.device,
            "allocated_gb": self.allocated / (1024**3),
            "cached_gb": self.cached / (1024**3),
            "total_gb": self.total / (1024**3),
            "free_gb": self.free / (1024**3),
            "utilization_percent": self.utilization_percent,
        }


@dataclass
class PerformanceMetrics:
    """Performance metrics for memory operations."""

    peak_memory_gb: float = 0.0
    average_memory_gb: float = 0.0
    oom_events: int = 0
    fallback_events: int = 0
    avg_batch_time_ms: float = 0.0
    throughput_docs_per_sec: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "peak_memory_gb": self.peak_memory_gb,
            "average_memory_gb": self.average_memory_gb,
            "oom_events": self.oom_events,
            "fallback_events": self.fallback_events,
            "avg_batch_time_ms": self.avg_batch_time_ms,
            "throughput_docs_per_sec": self.throughput_docs_per_sec,
        }


class MemoryMonitor:
    """Base memory monitoring class."""

    def __init__(self, history_size: int = 100):
        self.history_size = history_size
        self.history: deque = deque(maxlen=history_size)
        self._lock = threading.Lock()

    def record(self, snapshot: MemorySnapshot) -> None:
        """Record a memory snapshot."""
        with self._lock:
            self.history.append(snapshot)

    def get_history(self) -> List[MemorySnapshot]:
        """Get memory history."""
        with self._lock:
            return list(self.history)

    def clear_history(self) -> None:
        """Clear memory history."""
        with self._lock:
            self.history.clear()


class GPUMemoryMonitor(MemoryMonitor):
    """GPU-specific memory monitoring with real-time tracking."""

    def __init__(self, history_size: int = 100, update_interval: float = 0.5):
        super().__init__(history_size)
        self.update_interval = update_interval
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._callbacks: List[Callable[[Dict], None]] = []

        # Performance metrics
        self.metrics = PerformanceMetrics()
        self._peak_memory = 0.0
        self._memory_samples = deque(maxlen=1000)

    def start_monitoring(self) -> None:
        """Start background memory monitoring."""
        if self._monitoring:
            return

        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("GPU memory monitoring started")

    def stop_monitoring(self) -> None:
        """Stop background memory monitoring."""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        logger.info("GPU memory monitoring stopped")

    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        while self._monitoring:
            try:
                usage = self.get_current_usage()
                self._record_usage(usage)

                # Execute callbacks
                for callback in self._callbacks:
                    try:
                        callback(usage)
                    except Exception as e:
                        logger.warning(f"Memory callback error: {e}")

                time.sleep(self.update_interval)
            except Exception as e:
                logger.error(f"Memory monitoring error: {e}")
                time.sleep(1.0)

    def _record_usage(self, usage: Dict) -> None:
        """Record current GPU memory usage."""
        for device, info in usage.items():
            if device.startswith("cuda"):
                snapshot = MemorySnapshot(
                    timestamp=time.time(),
                    device=device,
                    allocated=info["allocated"],
                    cached=info.get("cached", 0),
                    total=info["total"],
                    free=info["free"],
                    utilization_percent=info["utilization"],
                )
                self.record(snapshot)

                # Track peak memory
                allocated_gb = info["allocated"] / (1024**3)
                self._memory_samples.append(allocated_gb)
                self._peak_memory = max(self._peak_memory, allocated_gb)

                # Update metrics
                self.metrics.peak_memory_gb = self._peak_memory
                if self._memory_samples:
                    self.metrics.average_memory_gb = sum(self._memory_samples) / len(
                        self._memory_samples
                    )

    def add_callback(self, callback: Callable[[Dict], None]) -> None:
        """Add a callback for memory updates."""
        self._callbacks.append(callback)

    def get_current_usage(self) -> Dict[str, Dict]:
        """Get current GPU memory usage for all devices."""
        if not torch.cuda.is_available():
            return {"error": "CUDA not available"}

        usage = {}
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i)
            reserved = torch.cuda.memory_reserved(i)
            total = torch.cuda.get_device_properties(i).total_memory

            usage[f"cuda:{i}"] = {
                "allocated": allocated,
                "cached": reserved,
                "total": total,
                "free": total - allocated,
                "utilization": (allocated / total) * 100,
            }

        return usage

    def get_utilization_trend(self, window: int = 10) -> float:
        """Get GPU utilization trend over last N samples."""
        history = self.get_history()
        if len(history) < 2:
            return 0.0

        recent = history[-window:]
        if len(recent) < 2:
            return 0.0

        # Calculate trend (positive = increasing usage)
        utilizations = [s.utilization_percent for s in recent]
        return (utilizations[-1] - utilizations[0]) / len(recent)

    def predict_oom(self, additional_memory_gb: float, threshold: float = 0.9) -> bool:
        """Predict if an OOM will occur with additional memory allocation."""
        usage = self.get_current_usage()

        for device, info in usage.items():
            if device.startswith("cuda"):
                current_util = info["utilization"] / 100
                additional_util = (additional_memory_gb * 1024**3) / info["total"]
                predicted_util = current_util + additional_util

                if predicted_util > threshold:
                    return True

        return False

    def get_memory_pressure(self) -> str:
        """Get current memory pressure level."""
        usage = self.get_current_usage()

        for device, info in usage.items():
            if device.startswith("cuda"):
                util = info["utilization"]

                if util > 95:
                    return "critical"
                elif util > 85:
                    return "high"
                elif util > 70:
                    return "moderate"
                else:
                    return "low"

        return "unknown"


class CPUMemoryMonitor(MemoryMonitor):
    """CPU memory monitoring."""

    def __init__(self, history_size: int = 100):
        super().__init__(history_size)

    def get_current_usage(self) -> Dict:
        """Get current CPU memory usage."""
        memory = psutil.virtual_memory()

        return {
            "total": memory.total,
            "available": memory.available,
            "used": memory.used,
            "free": memory.free,
            "percent": memory.percent,
        }

    def record_snapshot(self) -> None:
        """Record current CPU memory state."""
        usage = self.get_current_usage()

        snapshot = MemorySnapshot(
            timestamp=time.time(),
            device="cpu",
            allocated=usage["used"],
            cached=0,  # CPU doesn't track cached separately in same way
            total=usage["total"],
            free=usage["available"],
            utilization_percent=usage["percent"],
        )
        self.record(snapshot)

    def get_memory_pressure(self) -> str:
        """Get current memory pressure level."""
        usage = self.get_current_usage()
        percent = usage["percent"]

        if percent > 95:
            return "critical"
        elif percent > 85:
            return "high"
        elif percent > 70:
            return "moderate"
        else:
            return "low"


class AdaptiveBatchSizeManager:
    """Dynamically adjusts batch size based on memory availability."""

    def __init__(
        self,
        device_manager,
        initial_batch_gpu: int = 64,
        initial_batch_cpu: int = 8,
        min_batch_size: int = 1,
        max_batch_gpu: int = 128,
        max_batch_cpu: int = 32,
        memory_threshold_high: float = 0.85,
        memory_threshold_critical: float = 0.95,
    ):
        self.device_manager = device_manager
        self.initial_batch_gpu = initial_batch_gpu
        self.initial_batch_cpu = initial_batch_cpu
        self.min_batch_size = min_batch_size
        self.max_batch_gpu = max_batch_gpu
        self.max_batch_cpu = max_batch_cpu
        self.memory_threshold_high = memory_threshold_high
        self.memory_threshold_critical = memory_threshold_critical

        # Current batch sizes
        self._current_batch_gpu = initial_batch_gpu
        self._current_batch_cpu = initial_batch_cpu

        # OOM tracking
        self._oom_count = 0
        self._last_oom_time: Optional[float] = None
        self._oom_cooldown_seconds = 30

        # Performance tracking
        self._batch_times = deque(maxlen=100)
        self._throughput_samples = deque(maxlen=100)

    def get_optimal_batch_size(self, model_size_mb: int = 2200) -> int:
        """Get optimal batch size considering current memory state."""
        device = self.device_manager.preferred_device
        memory_info = self.device_manager.get_memory_info()

        if device.startswith("cuda"):
            gpu = memory_info.get(device, {})
            if not gpu:
                return self._current_batch_gpu

            utilization = gpu.get("utilization", 0) / 100

            # Check if we need to reduce batch size
            if utilization > self.memory_threshold_critical:
                self._reduce_batch_size("gpu")
            elif utilization > self.memory_threshold_high:
                # Slight reduction
                self._current_batch_gpu = max(
                    self.min_batch_size, self._current_batch_gpu // 2
                )

            # Calculate based on available memory
            available_memory = gpu.get("free", 0) * 0.7  # Use 70% of free memory
            memory_per_batch = (model_size_mb * 1024 * 1024) * 1.2

            calculated_batch = int(available_memory / memory_per_batch)
            calculated_batch = max(self.min_batch_size, calculated_batch)
            calculated_batch = min(calculated_batch, self.max_batch_gpu)

            # Use the more conservative value
            self._current_batch_gpu = min(self._current_batch_gpu, calculated_batch)

            return self._current_batch_gpu
        else:
            # CPU batch sizing
            cpu = memory_info.get("cpu", {})
            available_memory = cpu.get("available", 0) * 0.5

            memory_per_batch = (model_size_mb * 1024 * 1024) * 0.5

            calculated_batch = int(available_memory / memory_per_batch)
            calculated_batch = max(self.min_batch_size, calculated_batch)
            calculated_batch = min(calculated_batch, self.max_batch_cpu)

            self._current_batch_cpu = calculated_batch
            return self._current_batch_cpu

    def _reduce_batch_size(self, device_type: str) -> None:
        """Reduce batch size due to memory pressure."""
        if device_type == "gpu":
            new_batch = max(self.min_batch_size, self._current_batch_gpu // 2)
            if new_batch != self._current_batch_gpu:
                logger.warning(
                    f"Reducing GPU batch size: {self._current_batch_gpu} -> {new_batch}"
                )
                self._current_batch_gpu = new_batch
                self._oom_count += 1
                self._last_oom_time = time.time()
        else:
            new_batch = max(self.min_batch_size, self._current_batch_cpu // 2)
            if new_batch != self._current_batch_cpu:
                logger.warning(
                    f"Reducing CPU batch size: {self._current_batch_cpu} -> {new_batch}"
                )
                self._current_batch_cpu = new_batch

    def record_batch_time(self, batch_size: int, time_ms: float) -> None:
        """Record batch processing time."""
        self._batch_times.append((batch_size, time_ms))

        # Calculate throughput
        if time_ms > 0:
            throughput = (batch_size / time_ms) * 1000  # docs per second
            self._throughput_samples.append(throughput)

    def get_performance_metrics(self) -> Dict:
        """Get current performance metrics."""
        avg_batch_time = 0.0
        if self._batch_times:
            avg_batch_time = sum(t for _, t in self._batch_times) / len(
                self._batch_times
            )

        avg_throughput = 0.0
        if self._throughput_samples:
            avg_throughput = sum(self._throughput_samples) / len(
                self._throughput_samples
            )

        return {
            "current_batch_gpu": self._current_batch_gpu,
            "current_batch_cpu": self._current_batch_cpu,
            "oom_count": self._oom_count,
            "avg_batch_time_ms": avg_batch_time,
            "avg_throughput_docs_per_sec": avg_throughput,
        }

    def should_fallback_to_cpu(self, required_memory_mb: int) -> bool:
        """Check if we should fallback to CPU due to GPU memory constraints."""
        if not self.device_manager.preferred_device.startswith("cuda"):
            return False

        # Check if in cooldown period
        if self._last_oom_time:
            time_since_oom = time.time() - self._last_oom_time
            if time_since_oom < self._oom_cooldown_seconds:
                return False

        return self.device_manager.requires_fallback(required_memory_mb)

    def reset(self) -> None:
        """Reset batch sizes to initial values."""
        self._current_batch_gpu = self.initial_batch_gpu
        self._current_batch_cpu = self.initial_batch_cpu
        self._batch_times.clear()
        self._throughput_samples.clear()


class OOMHandler:
    """Handles out-of-memory situations with graceful fallbacks."""

    def __init__(self, device_manager, batch_manager: AdaptiveBatchSizeManager):
        self.device_manager = device_manager
        self.batch_manager = batch_manager
        self._oom_strategies: List[Callable] = []

        # Register default strategies
        self._register_default_strategies()

    def _register_default_strategies(self) -> None:
        """Register default OOM handling strategies."""
        self._oom_strategies = [
            self._reduce_batch_size,
            self._clear_gpu_cache,
            self._fallback_to_cpu,
            self._use_smaller_model,
        ]

    def _reduce_batch_size(self) -> bool:
        """Strategy 1: Reduce batch size."""
        self.batch_manager._reduce_batch_size("gpu")
        return True

    def _clear_gpu_cache(self) -> bool:
        """Strategy 2: Clear GPU cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("Cleared GPU cache")
            return True
        return False

    def _fallback_to_cpu(self) -> bool:
        """Strategy 3: Fallback to CPU."""
        logger.warning("Falling back to CPU due to GPU memory constraints")
        self.batch_manager._oom_count += 1
        return True

    def _use_smaller_model(self) -> bool:
        """Strategy 4: Suggest using a smaller model."""
        logger.error("GPU memory exhausted. Consider using a smaller embedding model.")
        return False

    def handle_oom(self) -> str:
        """Execute OOM handling strategies in order."""
        for strategy in self._oom_strategies:
            try:
                if strategy():
                    return f"Applied strategy: {strategy.__name__}"
            except Exception as e:
                logger.error(f"OOM strategy {strategy.__name__} failed: {e}")

        return "All OOM strategies exhausted"

    def preallocate_check(self, required_memory_mb: int) -> bool:
        """Check if we can safely allocate memory."""
        if self.device_manager.preferred_device.startswith("cuda"):
            if self.batch_manager.should_fallback_to_cpu(required_memory_mb):
                self.handle_oom()
                return False
        return True


# Global instances
_gpu_memory_monitor: Optional[GPUMemoryMonitor] = None
_cpu_memory_monitor: Optional[CPUMemoryMonitor] = None
_batch_manager: Optional[AdaptiveBatchSizeManager] = None


def get_gpu_memory_monitor() -> GPUMemoryMonitor:
    """Get global GPU memory monitor instance."""
    global _gpu_memory_monitor
    if _gpu_memory_monitor is None:
        _gpu_memory_monitor = GPUMemoryMonitor()
    return _gpu_memory_monitor


def get_cpu_memory_monitor() -> CPUMemoryMonitor:
    """Get global CPU memory monitor instance."""
    global _cpu_memory_monitor
    if _cpu_memory_monitor is None:
        _cpu_memory_monitor = CPUMemoryMonitor()
    return _cpu_memory_monitor


def get_batch_manager() -> AdaptiveBatchSizeManager:
    """Get global batch manager instance."""
    global _batch_manager
    if _batch_manager is None:
        from .device_manager import get_device_manager

        device_manager = get_device_manager()
        _batch_manager = AdaptiveBatchSizeManager(device_manager)
    return _batch_manager
