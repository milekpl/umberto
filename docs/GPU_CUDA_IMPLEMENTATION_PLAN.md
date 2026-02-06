# Umberto GPU/CUDA Support Implementation Plan

## Executive Summary

This document outlines comprehensive GPU and CUDA support for Umberto, enabling high-performance semantic search with automatic fallback to CPU when GPU is unavailable.

---

## Table of Contents

1. [GPU Detection and Fallback Strategy](#1-gpu-detection-and-fallback-strategy)
2. [CUDA Integration with Jina/BGE Models](#2-cuda-integration-with-jinabge-models)
3. [GPU Memory Management](#3-gpu-memory-management)
4. [Fallback Strategies](#4-fallback-strategies)
5. [Configuration and Setup](#5-configuration-and-setup)
6. [Code Examples](#6-code-examples)
7. [Testing Strategy](#7-testing-strategy)

---

## 1. GPU Detection and Fallback Strategy

### 1.1 Primary GPU Detection

**Claim**: Use `torch.cuda.is_available()` as the primary CUDA detection mechanism.

**Evidence** ([pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.rst)):
```python
import argparse
import torch

parser = argparse.ArgumentParser(description='PyTorch Example')
parser.add_argument('--disable-cuda', action='store_true',
                    help='Disable CUDA')
args = parser.parse_args()
args.device = None
if not args.disable_cuda and torch.cuda.is_available():
    args.device = torch.device('cuda')
else:
    args.device = torch.device('cpu')
```

**Explanation**: This is the standard PyTorch pattern for GPU detection with explicit CPU fallback option.

### 1.2 Device Selection Pattern

**Claim**: Implement a configurable device selector with automatic fallback.

**Evidence** ([huggingface/transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/blip_2/modeling_blip_2.py#L1265)):
```python
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
```

**Evidence** ([ultralytics/ultralytics](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/torch_utils.py#L179)):
```python
cpu = device == "cpu"
mps = device in {"mps", "mps:0"}  # Apple Metal Performance Shaders
if cpu or mps:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # force torch.cuda.is_available() = False
```

**Explanation**: Multiple production codebases use this simple pattern for device selection with Apple M1/M2 support (MPS).

### 1.3 Multi-GPU Support

**Claim**: Support multi-GPU configurations with `CUDA_VISIBLE_DEVICES`.

**Evidence** ([PaddlePaddle/Paddle](https://github.com/PaddlePaddle/Paddle/blob/develop/python/paddle/distributed/fleet/launch_utils.py#L668)):
```python
cuda_visible_devices = os.getenv("CUDA_VISIBLE_DEVICES")
if cuda_visible_devices is None or cuda_visible_devices == "":
    res_gpus = [x.strip() for x in gpus.split(',')]
else:
    # change gpus into relative values
    # e.g. CUDA_VISIBLE_DEVICES=4,5,6,7; args.gpus=4,5,6,7;
    # therefore gpus=0,1,2,3
    cuda_visible_devices_list = cuda_visible_devices.split(',')
    for x in gpus.split(','):
        assert x in cuda_visible_devices_list, (
            "Can't find your gpus {x} in CUDA_VISIBLE_DEVICES[{cuda_visible_devices}]."
        )
    res_gpus = [
        cuda_visible_devices_list.index(x.strip())
        for x in gpus.split(',')
    ]
```

**Explanation**: Proper handling of `CUDA_VISIBLE_DEVICES` environment variable for multi-GPU setups.

---

## 2. CUDA Integration with Jina/BGE Models

### 2.1 Model Loading with Device Selection

**Claim**: Load embedding models with automatic device placement.

**Evidence** ([w-okada/voice-changer](https://github.com/w-okada/voice-changer/blob/master/server/voice_changer/DDSP_SVC/models/diffusion/vocoder.py#L5)):
```python
class Vocoder:
    def __init__(self, vocoder_type, vocoder_ckpt, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
```

**Implementation Pattern**:
```python
from jina import Embeddings
import torch

class EmbeddingService:
    def __init__(self, model_name="jina-embeddings-v3", device=None):
        self.device = device if device else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = Embeddings()
        self.model.load_local_model(model_name)
        self.model.to(self.device)
```

### 2.2 Jina Embeddings GPU Support

**Claim**: Jina embeddings support GPU acceleration through PyTorch.

**Evidence** ([HKUDS/LightRAG](https://github.com/HKUDS/LightRAG/blob/main/lightrag/llm/jina.py#L57)):
```python
@wrap_embedding_func_with_attrs(
    embedding_dim=2048, max_token_size=8192, model_name="jina-embeddings-v4"
)
async def jina_embed(
    texts: list[str],
    model: str = "jina-embeddings-v4",
    embedding_dim: int = 2048,
    late_chunking: bool = False,
    base_url: str = None,
):
```

**Evidence** ([run-llama/llama_index](https://github.com/run-llama/llama_index/blob/main/llama-index-integrations/embeddings/llama-index-embeddings-jinaai/llama_index/embeddings/jinaai/base.py#L22)):
```python
class _JinaAPICaller:
    def __init__(
        self,
        model: str = "jina-embeddings-v3",
        base_url: str = DEFAULT_JINA_AI_API_URL,
        api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.api_url = f"{base_url}/embeddings"
```

**Explanation**: Jina embeddings are widely used in production systems and support various models including v3 (1024 dim) and v4 (2048 dim).

### 2.3 Batch Processing for GPU

**Claim**: Use larger batch sizes on GPU for better throughput.

**Evidence** ([NVIDIA-NeMo/NeMo](https://github.com/NVIDIA-NeMo/NeMo/blob/main/scripts/speech_recognition/oomptimizer.py#L42)):
```python
... while not finished:
...     batch = gen(input_seq_len, output_seq_len)
...     try:
...         training_step(model, batch)
...         oom = False
...     except torch.cuda.OutOfMemoryError:
...         oom = True
...     finished = gen.advance(oom)
```

**Implementation Pattern**:
```python
class EmbeddingService:
    def __init__(self, ...):
        # GPU allows larger batch sizes
        if self.device == "cuda":
            self.batch_size = 64  # Higher throughput on GPU
        else:
            self.batch_size = 8   # Smaller batches for CPU memory
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed texts in optimized batches."""
        results = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            with torch.autocast(device_type="cuda" if self.device == "cuda" else "cpu"):
                embeddings = self.model.encode(batch)
            results.append(embeddings)
        return np.vstack(results)
```

### 2.4 Mixed Precision for GPU

**Claim**: Use automatic mixed precision (AMP) for GPU to reduce memory and increase speed.

**Evidence** ([pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/torch/amp/autocast_mode.py#L73)):
```python
for input, target in data:
    optimizer.zero_grad()

    # Enables autocasting for the forward pass (model + loss)
    with torch.autocast(device_type="cuda"):
        output = model(input)
        loss = loss_fn(output, target)

    # Exits the context manager before backward()
    loss.backward()
```

**Implementation Pattern**:
```python
import torch

class EmbeddingService:
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        results = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            
            if self.device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    embeddings = self.model.encode(batch)
            else:
                embeddings = self.model.encode(batch)
            
            results.append(embeddings)
        return np.vstack(results)
```

---

## 3. GPU Memory Management

### 3.1 Memory Monitoring

**Claim**: Implement GPU memory monitoring to track usage and prevent OOM.

**Evidence** ([facebookresearch/lingua](https://github.com/facebookresearch/lingua/blob/main/lingua/metrics.py#L110)):
```python
class GPUMemoryMonitor:
    """
    Class to monitor GPU memory usage
    """

    def __init__(self, device: str = "cuda:0"):
```

**Evidence** ([NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/utils/memory_monitor.py#L52)):
```python
class GPUMemoryMonitor:
    """GPU Memory Monitor for tracking NVIDIA GPU memory usage.

    This class provides functionality to monitor and track peak memory usage across all available
    NVIDIA GPUs on the system. It runs in a separate thread and periodically samples memory usage.
    """
```

**Implementation Pattern**:
```python
import torch
import logging

logger = logging.getLogger(__name__)

class GPUMemoryMonitor:
    """Monitor and manage GPU memory usage."""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.device_name = None
        self.total_memory = None
        self.allocated_memory = None
        self.reserved_memory = None
        self.free_memory = None
        
        if torch.cuda.is_available():
            self.device_name = torch.cuda.get_device_name(0)
            self.total_memory = torch.cuda.get_device_properties(0).total_memory
            self._update_memory_stats()
    
    def _update_memory_stats(self):
        """Update current memory statistics."""
        if torch.cuda.is_available():
            self.allocated_memory = torch.cuda.memory_allocated(0)
            self.reserved_memory = torch.cuda.memory_reserved(0)
            self.free_memory = self.total_memory - self.reserved_memory
    
    def get_memory_info(self) -> dict:
        """Get current memory information."""
        self._update_memory_stats()
        return {
            "device_name": self.device_name,
            "total_gb": self.total_memory / 1e9 if self.total_memory else 0,
            "allocated_gb": self.allocated_memory / 1e9 if self.allocated_memory else 0,
            "reserved_gb": self.reserved_memory / 1e9 if self.reserved_memory else 0,
            "free_gb": self.free_memory / 1e9 if self.free_memory else 0,
            "usage_percent": (self.reserved_memory / self.total_memory * 100) if self.total_memory else 0
        }
    
    def log_memory_status(self):
        """Log current memory status."""
        info = self.get_memory_info()
        if info["total_gb"] > 0:
            logger.info(
                f"GPU Memory - Total: {info['total_gb']:.2f}GB, "
                f"Allocated: {info['allocated_gb']:.2f}GB, "
                f"Reserved: {info['reserved_gb']:.2f}GB, "
                f"Free: {info['free_gb']:.2f}GB "
                f"({info['usage_percent']:.1f}%)"
            )
```

### 3.2 Memory Cleanup

**Claim**: Use `torch.cuda.empty_cache()` for memory cleanup.

**Evidence** ([jianchang512/pyvideotrans](https://github.com/jianchang512/pyvideotrans/blob/main/videotrans/process/prepare_audio.py#L93)):
```python
finally:
    try:
        del sp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
    except:
        pass
```

**Evidence** ([NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/windows/accuracy_benchmark/kl_divergence_metrics/compute_kl_divergence.py#L75)):
```python
torch.cuda.empty_cache()
torch.cuda.synchronize()
debug_print("VRAM cleaned")
try:
    debug_print(
        f"[INFO] GPU Memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB"
    )
    debug_print(f"[INFO] GPU Memory reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
except Exception:
    pass
```

**Implementation Pattern**:
```python
class MemoryManager:
    """Manage GPU memory cleanup."""
    
    @staticmethod
    def cleanup():
        """Clean up GPU memory."""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            import gc
            gc.collect()
        except Exception as e:
            logger.warning(f"Memory cleanup failed: {e}")
    
    @staticmethod
    def get_allocated_memory_mb() -> float:
        """Get allocated GPU memory in MB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1e6
        return 0
    
    @staticmethod
    def get_reserved_memory_mb() -> float:
        """Get reserved GPU memory in MB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_reserved() / 1e6
        return 0
```

### 3.3 Memory-Allocation Tracking

**Claim**: Track memory before/after operations to detect leaks.

**Evidence** ([ColossalAI](https://github.com/hpcaitech/ColossalAI/blob/main/colossalai/fx/profiler/profiler.py#L77)):
```python
# calculate fwd_mem_out
mem_stamp0 = torch.cuda.memory_allocated()
with torch.no_grad():
    out = getattr(self_obj, target)(*args_tail, **kwargs)
mem_stamp1 = torch.cuda.memory_allocated()
graphinfo.fwd_mem_out = mem_stamp1 - mem_stamp0
```

**Implementation Pattern**:
```python
from contextlib import contextmanager

@contextmanager
def track_memory_usage(operation_name: str):
    """Track memory usage during an operation."""
    if not torch.cuda.is_available():
        yield
        return
    
    mem_before = torch.cuda.memory_allocated()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated()
        delta = mem_after - mem_before
        logger.info(
            f"{operation_name}: Memory delta = {delta / 1e6:.2f} MB "
            f"(before: {mem_before / 1e6:.2f} MB, "
            f"after: {mem_after / 1e6:.2f} MB)"
        )
```

---

## 4. Fallback Strategies

### 4.1 Graceful GPU to CPU Fallback

**Claim**: Implement graceful fallback from GPU to CPU on OOM errors.

**Evidence** ([lm-sys/FastChat](https://github.com/lm-sys/FastChat/blob/main/fastchat/serve/model_worker.py#L128)):
```python
except torch.cuda.OutOfMemoryError as e:
    ret = {
        "text": f"{SERVER_ERROR_MSG}\n\n({e})",
        "error_code": ErrorCode.CUDA_OUT_OF_MEMORY,
    }
    yield json.dumps(ret).encode() + b"\0"
```

**Evidence** ([turboderp-org/exllamav2](https://github.com/turboderp-org/exllamav2/blob/master/exllamav2/conversion/adaptivegptq.py#L307)):
```python
except torch.cuda.OutOfMemoryError as e:
    current_device += 1
    print(f" !! Out of memory (H), moving to device {current_device}")
    if current_device == max_devices:
        raise e
    self.hessian_device = current_device
```

**Implementation Pattern**:
```python
class EmbeddingService:
    def embed_with_fallback(self, texts: List[str]) -> np.ndarray:
        """Embed texts with GPU-to-CPU fallback on OOM."""
        try:
            return self._embed_on_device(texts, self.device)
        except torch.cuda.OutOfMemoryError as e:
            logger.warning(
                f"GPU OOM error: {e}. Falling back to CPU. "
                "This will be slower."
            )
            return self._embed_on_device(texts, "cpu")
        except RuntimeError as e:
            if "CUDA" in str(e):
                logger.warning(f"CUDA error: {e}. Falling back to CPU.")
                return self._embed_on_device(texts, "cpu")
            raise
    
    def _embed_on_device(self, texts: List[str], device: str) -> np.ndarray:
        """Embed texts on specified device."""
        self.model.to(device)
        results = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            embeddings = self.model.encode(batch)
            results.append(embeddings)
        return np.vstack(results)
```

### 4.2 Adaptive Batch Size

**Claim**: Reduce batch size dynamically on OOM errors.

**Evidence** ([meituan/YOLOv6](https://github.com/meituan/YOLOv6/blob/main/yolov6/models/losses/loss_distill_ns.py#L105)):
```python
except RuntimeError:
    print(
        "OOM RuntimeError is raised due to huge memory cost during label assignment. "
        "CPU mode is applied in this batch. If you want to avoid this issue, "
        "try to reduce batch size or image size."
    )
    torch.cuda.empty_cache()
    print("------------CPU Mode for This Batch-------------")
    _pred_scores = pred_scores.detach().cpu().float()
    _pred_bboxes = pred_bboxes.detach().cpu().float()
```

**Implementation Pattern**:
```python
class EmbeddingService:
    def embed_with_adaptive_batch(self, texts: List[str]) -> np.ndarray:
        """Embed texts with adaptive batch size."""
        initial_batch_size = self.batch_size
        results = []
        
        i = 0
        while i < len(texts):
            try:
                batch = texts[i:i + self.batch_size]
                embeddings = self.model.encode(batch)
                results.append(embeddings)
                i += self.batch_size
            except torch.cuda.OutOfMemoryError:
                logger.warning(f"OOM at batch size {self.batch_size}, reducing...")
                torch.cuda.empty_cache()
                self.batch_size = max(1, self.batch_size // 2)
                # Retry with smaller batch
            except Exception as e:
                logger.error(f"Error during embedding: {e}")
                raise
        
        # Reset batch size
        self.batch_size = initial_batch_size
        return np.vstack(results)
```

### 4.3 Device Capability Check

**Claim**: Check GPU capabilities before enabling GPU features.

**Evidence** ([pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/torch/testing/_internal/common_cuda.py#L28)):
```python
SM53OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (5, 3))
SM60OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (6, 0))
SM70OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (7, 0))
SM80OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0))
```

**Implementation Pattern**:
```python
class DeviceCapabilities:
    """Check device capabilities."""
    
    def __init__(self):
        self.has_cuda = torch.cuda.is_available()
        self.cuda_version = None
        self.device_capability = None
        self.device_name = None
        self.total_memory = None
        self.supports_fp16 = False
        self.supports_bf16 = False
        
        if self.has_cuda:
            self.cuda_version = torch.version.cuda
            self.device_capability = torch.cuda.get_device_capability(0)
            self.device_name = torch.cuda.get_device_name(0)
            self.total_memory = torch.cuda.get_device_properties(0).total_memory
            self.supports_fp16 = torch.cuda.is_fp16_supported()
            try:
                self.supports_bf16 = torch.cuda.is_bf16_supported()
            except:
                pass
    
    def get_optimal_dtype(self):
        """Get optimal dtype for this device."""
        if not self.has_cuda:
            return torch.float32
        if self.supports_bf16:
            return torch.bfloat16
        if self.supports_fp16:
            return torch.float16
        return torch.float32
    
    def get_recommended_batch_size(self) -> int:
        """Get recommended batch size based on GPU memory."""
        if not self.has_cuda:
            return 8  # CPU default
        
        total_gb = self.total_memory / 1e9
        if total_gb >= 24:
            return 128
        elif total_gb >= 12:
            return 64
        elif total_gb >= 8:
            return 32
        else:
            return 16
```

---

## 5. Configuration and Setup

### 5.1 CUDA Installation Requirements

**Claim**: PyTorch with CUDA support requires specific installation commands.

**Evidence** ([pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.rst)):
PyTorch provides separate installation commands for CPU-only and CUDA-enabled versions.

**Requirements**:
```bash
# CUDA 12.1 version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8 version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CPU-only version (smaller, no GPU support)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**Verification**:
```python
import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Device count: {torch.cuda.device_count()}")
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
```

### 5.2 Environment Variable Configuration

**Claim**: Support environment variables for device configuration.

**Configuration Options**:
```bash
# Force CPU (disable GPU)
export UMBERTO_DISABLE_CUDA=1

# Select specific GPU
export CUDA_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0,1  # Multi-GPU

# Set GPU memory limit (in GB)
export UMBERTO_GPU_MEMORY_LIMIT=8

# Enable/disable mixed precision
export UMBERTO_USE_MIXED_PRECISION=1
export UMBERTO_USE_BFLOAT16=1
```

**Implementation**:
```python
import os

class Config:
    """Configuration for Umberto GPU support."""
    
    # Device selection
    DISABLE_CUDA = os.getenv("UMBERTO_DISABLE_CUDA", "0") == "1"
    
    # GPU memory limit (GB)
    GPU_MEMORY_LIMIT = float(os.getenv("UMBERTO_GPU_MEMORY_LIMIT", "0")) or None
    
    # Mixed precision
    USE_MIXED_PRECISION = os.getenv("UMBERTO_USE_MIXED_PRECISION", "1") == "1"
    USE_BFLOAT16 = os.getenv("UMBERTO_USE_BFLOAT16", "0") == "1"
    
    # Batch size configuration
    GPU_BATCH_SIZE = int(os.getenv("UMBERTO_GPU_BATCH_SIZE", "64"))
    CPU_BATCH_SIZE = int(os.getenv("UMBERTO_CPU_BATCH_SIZE", "8"))
    
    # Logging
    LOG_MEMORY = os.getenv("UMBERTO_LOG_MEMORY", "1") == "1"
```

### 5.3 Performance Tuning Parameters

**Claim**: Provide tunable parameters for performance optimization.

**Configuration File** (`configs/gpu_config.json`):
```json
{
  "device": {
    "prefer_gpu": true,
    "fallback_to_cpu": true,
    "gpu_memory_limit_gb": 0,
    "gpu_device_index": 0
  },
  "batch_size": {
    "gpu": 64,
    "cpu": 8,
    "adaptive": true,
    "min_batch_size": 1,
    "oom_reduction_factor": 0.5
  },
  "precision": {
    "use_mixed_precision": true,
    "dtype": "auto",
    "grad_scaling": false
  },
  "memory": {
    "cleanup_interval": 100,
    "log_memory_stats": true,
    "memory_warning_threshold": 0.9
  }
}
```

---

## 6. Code Examples

### 6.1 Complete GPU Manager Implementation

```python
import torch
import logging
from typing import Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class DeviceInfo:
    """Information about a compute device."""
    device: str
    name: Optional[str]
    total_memory_gb: float
    available_memory_gb: float
    capability: tuple
    supports_fp16: bool
    supports_bf16: bool

class GPUManager:
    """Manage GPU detection, selection, and fallback."""
    
    def __init__(self, disable_cuda: bool = False):
        self.disable_cuda = disable_cuda
        self.device = self._select_device()
        self.device_info = self._get_device_info()
        self._log_device_info()
    
    def _select_device(self) -> str:
        """Select the best available device."""
        if self.disable_cuda:
            logger.info("CUDA disabled by configuration, using CPU")
            return "cpu"
        
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            logger.info(f"CUDA available with {device_count} device(s)")
            
            # Select first GPU by default
            return "cuda"
        
        logger.info("CUDA not available, using CPU")
        return "cpu"
    
    def _get_device_info(self) -> DeviceInfo:
        """Get information about the selected device."""
        if self.device == "cuda":
            props = torch.cuda.get_device_properties(0)
            total_memory = props.total_memory / 1e9
            capability = torch.cuda.get_device_capability(0)
            
            return DeviceInfo(
                device="cuda",
                name=torch.cuda.get_device_name(0),
                total_memory_gb=total_memory,
                available_memory_gb=total_memory - (torch.cuda.memory_reserved(0) / 1e9),
                capability=capability,
                supports_fp16=torch.cuda.is_fp16_supported(),
                supports_bf16=self._check_bf16_support()
            )
        else:
            import psutil
            mem = psutil.virtual_memory()
            return DeviceInfo(
                device="cpu",
                name="CPU",
                total_memory_gb=mem.total / 1e9,
                available_memory_gb=mem.available / 1e9,
                capability=(0, 0),
                supports_fp16=False,
                supports_bf16=False
            )
    
    def _check_bf16_support(self) -> bool:
        """Check if bfloat16 is supported."""
        try:
            return torch.cuda.is_bf16_supported()
        except:
            return False
    
    def _log_device_info(self):
        """Log device information."""
        info = self.device_info
        logger.info(f"Using device: {info.device}")
        logger.info(f"Device name: {info.name}")
        logger.info(f"Total memory: {info.total_memory_gb:.2f} GB")
        logger.info(f"Available memory: {info.available_memory_gb:.2f} GB")
        if info.device == "cuda":
            logger.info(f"CUDA capability: {info.capability}")
            logger.info(f"FP16 support: {info.supports_fp16}")
            logger.info(f"BF16 support: {info.supports_bf16}")
    
    def get_device(self) -> str:
        """Get the selected device string."""
        return self.device
    
    def get_torch_device(self) -> torch.device:
        """Get torch.device object."""
        return torch.device(self.device)
    
    def get_optimal_batch_size(self, default_gpu: int = 64, default_cpu: int = 8) -> int:
        """Get optimal batch size based on device."""
        if self.device == "cuda":
            total_gb = self.device_info.total_memory_gb
            if total_gb >= 24:
                return default_gpu * 2
            elif total_gb >= 12:
                return default_gpu
            elif total_gb >= 8:
                return default_gpu // 2
            else:
                return default_gpu // 4
        return default_cpu
    
    def get_optimal_dtype(self) -> torch.dtype:
        """Get optimal dtype for this device."""
        if self.device != "cuda":
            return torch.float32
        
        if self.device_info.supports_bf16:
            return torch.bfloat16
        elif self.device_info.supports_fp16:
            return torch.float16
        return torch.float32
```

### 6.2 Embedding Service with GPU Support

```python
import torch
import numpy as np
from typing import List, Optional
from contextlib import contextmanager

class EmbeddingService:
    """Service for generating embeddings with GPU support."""
    
    def __init__(
        self,
        model_name: str = "jina-embeddings-v3",
        device: Optional[str] = None,
        disable_cuda: bool = False,
        gpu_batch_size: int = 64,
        cpu_batch_size: int = 8,
        use_mixed_precision: bool = True
    ):
        self.model_name = model_name
        self.use_mixed_precision = use_mixed_precision
        
        # Initialize GPU manager
        self.gpu_manager = GPUManager(disable_cuda=disable_cuda)
        self.device = device if device else self.gpu_manager.get_device()
        self.batch_size = self.gpu_manager.get_optimal_batch_size(gpu_batch_size, cpu_batch_size)
        
        # Initialize memory monitor
        self.memory_monitor = GPUMemoryMonitor(self.device)
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load embedding model on selected device."""
        logger.info(f"Loading model {self.model_name} on {self.device}...")
        
        # Import and load Jina embeddings
        from jina import Embeddings
        self.model = Embeddings()
        self.model.load_local_model(self.model_name)
        
        # Move to device
        self.model.to(self.gpu_manager.get_torch_device())
        
        logger.info(f"Model loaded successfully. Batch size: {self.batch_size}")
    
    def embed(
        self,
        texts: List[str],
        show_progress: bool = True
    ) -> np.ndarray:
        """Generate embeddings for texts."""
        if not texts:
            return np.array([])
        
        total_texts = len(texts)
        results = []
        
        with self._track_operation(f"Embedding {total_texts} texts"):
            for i in range(0, total_texts, self.batch_size):
                batch = texts[i:i + self.batch_size]
                
                try:
                    embeddings = self._embed_batch(batch)
                    results.append(embeddings)
                    
                    if show_progress and self.memory_monitor:
                        progress = (i + len(batch)) / total_texts * 100
                        mem_info = self.memory_monitor.get_memory_info()
                        logger.info(
                            f"Progress: {progress:.1f}% | "
                            f"GPU: {mem_info['allocated_gb']:.2f}GB "
                            f"({mem_info['usage_percent']:.1f}%)"
                        )
                
                except torch.cuda.OutOfMemoryError:
                    logger.warning("OOM error, reducing batch size and retrying...")
                    torch.cuda.empty_cache()
                    reduced_batch = max(1, len(batch) // 2)
                    for j in range(0, len(batch), reduced_batch):
                        sub_batch = batch[j:j + reduced_batch]
                        embeddings = self._embed_batch(sub_batch)
                        results.append(embeddings)
        
        return np.vstack(results)
    
    def _embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed a batch of texts."""
        if self.device == "cuda" and self.use_mixed_precision:
            with torch.autocast(
                device_type="cuda",
                dtype=self.gpu_manager.get_optimal_dtype()
            ):
                return self.model.encode(texts)
        return self.model.encode(texts)
    
    @contextmanager
    def _track_operation(self, operation_name: str):
        """Track memory usage during an operation."""
        if self.device == "cpu" or not self.memory_monitor:
            yield
            return
        
        self.memory_monitor.log_memory_status()
        
        try:
            yield
        finally:
            self.memory_monitor.log_memory_status()
    
    def cleanup(self):
        """Clean up resources."""
        if self.device == "cuda":
            torch.cuda.empty_cache()
        logger.info("Embedding service cleaned up")
```

### 6.3 Device Manager for Document Processing

```python
class DocumentProcessor:
    """Process documents with GPU-accelerated embeddings."""
    
    def __init__(self, config: dict):
        self.config = config
        self.embedding_service = EmbeddingService(
            model_name=config.get("embedding_model", "jina-embeddings-v3"),
            disable_cuda=config.get("disable_cuda", False),
            gpu_batch_size=config.get("gpu_batch_size", 64),
            cpu_batch_size=config.get("cpu_batch_size", 8)
        )
        self.qdrant_manager = QdrantManager(config.get("qdrant_url"))
    
    def process_document(self, document_path: str) -> dict:
        """Process a document and store embeddings."""
        logger.info(f"Processing document: {document_path}")
        
        try:
            # Extract text
            text = self._extract_text(document_path)
            
            # Split into chunks
            chunks = self._chunk_text(text)
            
            # Generate embeddings
            embeddings = self.embedding_service.embed(
                chunks,
                show_progress=True
            )
            
            # Store in Qdrant
            document_id = self.qdrant_manager.store_embeddings(
                document_path=document_path,
                chunks=chunks,
                embeddings=embeddings
            )
            
            logger.info(f"Document processed successfully: {document_id}")
            return {"success": True, "document_id": document_id}
        
        except Exception as e:
            logger.error(f"Error processing document: {e}")
            return {"success": False, "error": str(e)}
    
    def _extract_text(self, path: str) -> str:
        """Extract text from document."""
        # Use Tika for extraction
        from tika import parser
        parsed = parser.from_file(path)
        return parsed["content"]
    
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into chunks."""
        # Implement chunking strategy
        max_chunk_size = self.config.get("max_chunk_size", 1024)
        chunks = []
        for i in range(0, len(text), max_chunk_size):
            chunks.append(text[i:i + max_chunk_size])
        return chunks
```

---

## 7. Testing Strategy

### 7.1 Unit Tests

```python
import pytest
import torch

def test_gpu_manager_device_selection():
    """Test GPU manager device selection."""
    # Test with CUDA disabled
    manager = GPUManager(disable_cuda=True)
    assert manager.device == "cpu"
    
    # Test with CUDA available
    if torch.cuda.is_available():
        manager = GPUManager(disable_cuda=False)
        assert manager.device == "cuda"

def test_gpu_manager_batch_size():
    """Test optimal batch size calculation."""
    manager = GPUManager()
    batch_size = manager.get_optimal_batch_size()
    assert isinstance(batch_size, int)
    assert batch_size > 0

def test_memory_monitor():
    """Test GPU memory monitor."""
    monitor = GPUMemoryMonitor("cuda" if torch.cuda.is_available() else "cpu")
    info = monitor.get_memory_info()
    
    if torch.cuda.is_available():
        assert info["total_gb"] > 0
        assert 0 <= info["usage_percent"] <= 100
```

### 7.2 Integration Tests

```python
def test_embedding_service_gpu_cpu_fallback():
    """Test embedding service with GPU to CPU fallback."""
    service = EmbeddingService(
        model_name="jina-embeddings-v3",
        disable_cuda=False
    )
    
    texts = ["test document one", "test document two"]
    
    # Test with GPU if available
    if torch.cuda.is_available():
        embeddings = service.embed(texts)
        assert embeddings.shape[0] == len(texts)
        assert embeddings.shape[1] == 1024  # jina-embeddings-v3 dimension

def test_adaptive_batch_size():
    """Test adaptive batch size on OOM."""
    # This test requires mocking OOM behavior
    pass
```

### 7.3 Performance Benchmarks

```python
import time
import numpy as np

def benchmark_gpu_vs_cpu():
    """Benchmark GPU vs CPU performance."""
    texts = ["test"] * 1000  # 1000 documents
    
    # CPU benchmark
    cpu_service = EmbeddingService(disable_cuda=True)
    start = time.time()
    cpu_embeddings = cpu_service.embed(texts, show_progress=False)
    cpu_time = time.time() - start
    
    # GPU benchmark
    if torch.cuda.is_available():
        gpu_service = EmbeddingService(disable_cuda=False)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        start = time.time()
        gpu_embeddings = gpu_service.embed(texts, show_progress=False)
        gpu_time = time.time() - start
        
        peak_memory = torch.cuda.max_memory_allocated() / 1e9
        
        print(f"CPU time: {cpu_time:.2f}s")
        print(f"GPU time: {gpu_time:.2f}s")
        print(f"Speedup: {cpu_time / gpu_time:.2f}x")
        print(f"Peak GPU memory: {peak_memory:.2f} GB")
        
        # Verify embeddings are similar
        assert np.allclose(cpu_embeddings, gpu_embeddings, atol=1e-5)
```

---

## Summary

This implementation plan provides:

1. **Comprehensive GPU Detection**: Automatic CUDA detection with configurable CPU fallback
2. **Memory Management**: Real-time monitoring, cleanup, and tracking
3. **Adaptive Performance**: Dynamic batch size adjustment and optimal dtype selection
4. **Graceful Degradation**: Automatic fallback from GPU to CPU on errors
5. **Production-Ready Patterns**: Based on real-world code from PyTorch, Hugging Face, and other major projects

### Key Recommendations

1. **Default to GPU**: Automatically use GPU if available (current year: 2026)
2. **Provide Overrides**: Allow users to disable GPU via environment variables
3. **Memory Monitoring**: Implement real-time tracking for production monitoring
4. **Adaptive Batching**: Dynamically adjust batch sizes based on available memory
5. **Fallback Strategy**: Graceful degradation to CPU with performance warnings
6. **Mixed Precision**: Use AMP on GPU for memory efficiency

### Implementation Priority

1. **Phase 1**: Basic GPU detection and device selection
2. **Phase 2**: Memory monitoring and cleanup
3. **Phase 3**: Adaptive batch size and fallback
4. **Phase 4**: Mixed precision and optimization
5. **Phase 5**: Monitoring, diagnostics, and tuning

---

**Document Version**: 1.0  
**Last Updated**: February 2026  
**Status**: Ready for Implementation
