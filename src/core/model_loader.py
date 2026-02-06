"""
Model Loader - GPU-Optimized Model Loading with Mixed Precision

Handles device-aware model loading with automatic fallbacks,
mixed precision support, and memory optimization.
"""

import torch
from transformers import AutoTokenizer, AutoModel
from typing import Optional, Dict, Any, Tuple
import logging
import time

logger = logging.getLogger(__name__)


class MixedPrecisionManager:
    """Manages mixed precision (AMP) for GPU inference."""

    def __init__(self, enabled: bool = True, dtype: torch.dtype = torch.float16):
        self.enabled = enabled and torch.cuda.is_available()
        self.dtype = dtype
        self.scaler = None

        if self.enabled:
            try:
                self.scaler = torch.cuda.amp.GradScaler()
                logger.info(f"AMP enabled with dtype {dtype}")
            except Exception as e:
                logger.warning(f"Failed to initialize AMP scaler: {e}")
                self.enabled = False

    def context(self):
        """Get context manager for AMP."""
        if self.enabled:
            return torch.cuda.amp.autocast(dtype=self.dtype)
        else:
            return torch.no_grad()

    def scaler_context(self):
        """Get scaler context for training."""
        if self.enabled and self.scaler:
            return self.scaler.scale
        else:
            return lambda x: x

    def is_enabled(self) -> bool:
        return self.enabled


class ModelLoader:
    """GPU-optimized model loading with fallbacks."""

    # Model configurations with memory requirements
    MODEL_CONFIGS = {
        "high": {
            "name": "BAAI/bge-m3",
            "size_mb": 2200,
            "parameters": 568000000,
            "description": "Best quality, requires 4GB+ VRAM",
        },
        "medium": {
            "name": "BAAI/bge-small-en-v1.5",
            "size_mb": 127,
            "parameters": 33400000,
            "description": "Good quality, requires 2GB+ VRAM",
        },
        "low": {
            "name": "sentence-transformers/all-MiniLM-L6-v2",
            "size_mb": 90,
            "parameters": 22700000,
            "description": "Fast, requires 1GB+ VRAM",
        },
    }

    def __init__(
        self,
        device_manager=None,
        prefer_gpu: bool = True,
        auto_select: bool = True,
        quantization: Optional[str] = None,
    ):
        self.device_manager = device_manager
        self.prefer_gpu = prefer_gpu
        self.auto_select = auto_select
        self.quantization = quantization  # '4bit', '8bit', or None

        # Model instances
        self.model = None
        self.tokenizer = None
        self.current_tier = None
        self.current_device = None

        # AMP
        self.amp = MixedPrecisionManager()

        # Performance tracking
        self.load_time = 0.0
        self.memory_usage = {}

    def select_model_tier(self) -> str:
        """Automatically select model based on available memory."""
        if not self.auto_select:
            return "high"

        if self.device_manager is None:
            from .device_manager import get_device_manager

            self.device_manager = get_device_manager()

        # Get memory info
        memory_info = self.device_manager.get_memory_info()
        device = self.device_manager.preferred_device

        # Check available memory per tier
        for tier in ["low", "medium", "high"]:
            config = self.MODEL_CONFIGS[tier]
            required_memory = config["size_mb"]

            if device.startswith("cuda"):
                gpu_id = int(device.split(":")[1])
                gpu = memory_info.get(device, {})
                available = gpu.get("free", 0)

                # Need 2x for safety
                if available > required_memory * 1024 * 1024 * 2:
                    logger.info(f"Selected model tier: {tier} ({config['name']})")
                    return tier
            else:
                # CPU - more conservative
                cpu = memory_info.get("cpu", {})
                available = cpu.get("available", 0)

                if available > required_memory * 1024 * 1024 * 1.5:
                    logger.info(f"Selected model tier: {tier} ({config['name']})")
                    return tier

        # Fallback to lowest tier
        logger.warning("Insufficient memory for recommended models, using smallest")
        return "low"

    def load_model(
        self, model_tier: Optional[str] = None, device: Optional[str] = None
    ) -> Tuple[Any, Any]:
        """
        Load model with GPU optimization.

        Args:
            model_tier: 'high', 'medium', 'low' or None for auto
            device: Device string or None for auto

        Returns:
            Tuple of (model, tokenizer)
        """
        start_time = time.time()

        # Auto-select if not specified
        if model_tier is None:
            model_tier = self.select_model_tier()

        if device is None:
            if self.device_manager is None:
                from .device_manager import get_device_manager

                self.device_manager = get_device_manager()
            device = self.device_manager.preferred_device

        config = self.MODEL_CONFIGS[model_tier]
        model_name = config["name"]

        logger.info(f"Loading model: {model_name} on {device}")

        try:
            # Determine torch dtype based on quantization
            if self.quantization == "4bit":
                torch_dtype = torch.int8
            elif self.quantization == "8bit":
                torch_dtype = torch.float16
            else:
                torch_dtype = None  # Auto

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

            # Load model with optimizations
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch_dtype,
                "low_cpu_mem_usage": True,
            }

            # Add device mapping
            if device.startswith("cuda"):
                model_kwargs["device_map"] = device
                model_kwargs["load_in_4bit"] = self.quantization == "4bit"
                model_kwargs["load_in_8bit"] = self.quantization == "8bit"

            self.model = AutoModel.from_pretrained(model_name, **model_kwargs)

            # If not using device_map, move to device manually
            if not hasattr(self.model, "device_map") and device.startswith("cuda"):
                self.model = self.model.to(device)

            # Set evaluation mode
            self.model.eval()

            # Record metrics
            self.load_time = time.time() - start_time
            self.current_tier = model_tier
            self.current_device = device

            # Track memory
            if device.startswith("cuda"):
                self.memory_usage = {
                    "allocated": torch.cuda.memory_allocated(),
                    "cached": torch.cuda.memory_reserved(),
                }

            logger.info(f"Model loaded successfully in {self.load_time:.2f}s")
            logger.info(f"Memory usage: {self.memory_usage}")

            return self.model, self.tokenizer

        except Exception as e:
            logger.error(f"Failed to load model: {e}")

            # Try fallback to lower tier
            if model_tier == "high":
                logger.warning("Falling back to medium tier model")
                return self.load_model("medium", device)
            elif model_tier == "medium":
                logger.warning("Falling back to low tier model")
                return self.load_model("low", device)
            else:
                raise

    def encode(
        self, texts: list, batch_size: int = 32, normalize_embeddings: bool = True
    ) -> torch.Tensor:
        """
        Encode texts to embeddings with GPU optimization.

        Args:
            texts: List of texts to encode
            batch_size: Batch size for encoding
            normalize_embeddings: Whether to L2 normalize

        Returns:
            Tensor of embeddings
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        device = self.current_device
        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            # Tokenize
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )

            # Move to device
            if device and not hasattr(self.model, "device_map"):
                encoded = {k: v.to(device) for k, v in encoded.items()}

            # Encode with AMP if available
            with self.amp.context():
                with torch.no_grad():
                    outputs = self.model(**encoded)

                    # Mean pooling
                    attention_mask = encoded["attention_mask"]
                    token_embeddings = outputs.last_hidden_state
                    input_mask_expanded = (
                        attention_mask.unsqueeze(-1)
                        .expand(token_embeddings.size())
                        .float()
                    )
                    sum_embeddings = torch.sum(
                        token_embeddings * input_mask_expanded, 1
                    )
                    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                    embeddings = sum_embeddings / sum_mask

                    # Normalize
                    if normalize_embeddings:
                        embeddings = torch.nn.functional.normalize(
                            embeddings, p=2, dim=1
                        )

                    all_embeddings.append(embeddings)

        # Concatenate all batches
        embeddings = torch.cat(all_embeddings, dim=0)

        return embeddings

    def get_memory_info(self) -> Dict:
        """Get current model memory usage."""
        if self.model is None:
            return {}

        if self.current_device and self.current_device.startswith("cuda"):
            return {
                "allocated_mb": torch.cuda.memory_allocated() / (1024**2),
                "cached_mb": torch.cuda.memory_reserved() / (1024**2),
                "device": self.current_device,
            }

        return {"device": self.current_device or "cpu"}

    def clear_memory(self) -> None:
        """Clear GPU memory."""
        if self.current_device and self.current_device.startswith("cuda"):
            torch.cuda.empty_cache()
            logger.info("Cleared GPU cache")


class EmbeddingCache:
    """LRU cache for embeddings."""

    def __init__(self, max_size_mb: int = 1024):
        self.max_size_mb = max_size_mb
        self.cache = {}
        self.access_order = []
        self.current_size_mb = 0.0

    def get(self, key: str) -> Optional[torch.Tensor]:
        """Get embedding from cache."""
        if key in self.cache:
            # Update access order
            self.access_order.remove(key)
            self.access_order.append(key)
            return self.cache[key]
        return None

    def put(self, key: str, embedding: torch.Tensor) -> None:
        """Add embedding to cache."""
        import numpy as np

        # Handle both torch.Tensor and numpy arrays
        if isinstance(embedding, np.ndarray):
            size_mb = (embedding.size * embedding.itemsize) / (1024**2)
        else:
            size_mb = (embedding.numel() * embedding.element_size()) / (1024**2)

        # Evict if needed
        while self.current_size_mb + size_mb > self.max_size_mb and self.cache:
            oldest_key = self.access_order.pop(0)
            removed = self.cache.pop(oldest_key)
            if isinstance(removed, np.ndarray):
                self.current_size_mb -= (removed.size * removed.itemsize) / (1024**2)
            else:
                self.current_size_mb -= (
                    removed.numel() * removed.element_size()
                ) / (1024**2)

        # Add new embedding
        self.cache[key] = embedding
        self.access_order.append(key)
        self.current_size_mb += size_mb

    def clear(self) -> None:
        """Clear cache."""
        self.cache.clear()
        self.access_order.clear()
        self.current_size_mb = 0.0

    def stats(self) -> Dict:
        """Get cache statistics."""
        return {
            "entries": len(self.cache),
            "size_mb": self.current_size_mb,
            "max_size_mb": self.max_size_mb,
        }


# Global instances
_model_loader: Optional[ModelLoader] = None
_embedding_cache: Optional[EmbeddingCache] = None


def get_model_loader() -> ModelLoader:
    """Get global model loader instance."""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
    return _model_loader


def get_embedding_cache(max_size_mb: int = 1024) -> EmbeddingCache:
    """Get global embedding cache instance."""
    global _embedding_cache
    if _embedding_cache is None:
        _embedding_cache = EmbeddingCache(max_size_mb)
    return _embedding_cache
