"""
Model Loader
============
Loads GGUF quantized models via llama-cpp-python.
Optimized for 6GB VRAM with intelligent layer offloading.
"""

import os
import gc
from pathlib import Path
from typing import Optional, Iterator
from loguru import logger

from ..config.settings import Settings, get_settings


class ModelLoader:
    """
    Loads and manages local GGUF models.
    
    For 6GB GPU:
      - Uses Q4_K_M quantization (best quality/size tradeoff)
      - Offloads ~28 layers to GPU for 7B models
      - Keeps embedding model on CPU
      
    Supported models (recommended for 6GB VRAM):
      - DeepSeek Coder 6.7B Q4_K_M  (~4.0GB)  [DEFAULT - best for coding]
      - CodeLlama 7B Q4_K_M          (~4.1GB)  [good fallback]
      - Mistral 7B Q4_K_M            (~4.1GB)  [general purpose]
      - Phi-3 Mini 3.8B Q4           (~2.3GB)  [fast, lighter tasks]
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._llm = None
        self._model_loaded = False

    @property
    def llm(self):
        if self._llm is None:
            self._llm = self._load_model()
        return self._llm

    def _load_model(self):
        """Load GGUF model with GPU offloading."""
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError(
                "llama-cpp-python not installed.\n"
                "Install with GPU support:\n"
                "  CMAKE_ARGS='-DLLAMA_CUDA=on' pip install llama-cpp-python\n"
                "Install CPU-only:\n"
                "  pip install llama-cpp-python"
            )

        model_path = self.settings.model_path
        cfg = self.settings.model

        if not model_path.exists():
            logger.warning(f"Model not found at {model_path}")
            logger.info("Run: lagent download-model  to fetch the default model")
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                f"Download with: lagent download-model --repo {cfg.model_repo}"
            )

        logger.info(f"Loading model: {model_path.name}")
        logger.info(f"GPU layers: {cfg.n_gpu_layers} | Context: {cfg.n_ctx}")

        llm = Llama(
            model_path=str(model_path),
            n_gpu_layers=cfg.n_gpu_layers,
            n_ctx=cfg.n_ctx,
            n_batch=cfg.n_batch,
            n_threads=cfg.n_threads,
            use_mmap=cfg.use_mmap,
            use_mlock=cfg.use_mlock,
            verbose=cfg.verbose,
        )
        
        self._model_loaded = True
        logger.success(f"Model loaded successfully!")
        return llm

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop: Optional[list] = None,
    ) -> str:
        """Generate a response using chat completion format."""
        cfg = self.settings.model
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens or cfg.max_tokens,
            temperature=temperature or cfg.temperature,
            top_p=cfg.top_p,
            repeat_penalty=cfg.repeat_penalty,
            stop=stop or [],
        )
        
        return response["choices"][0]["message"]["content"].strip()

    def stream(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """Stream tokens as they are generated."""
        cfg = self.settings.model
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        stream = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens or cfg.max_tokens,
            temperature=cfg.temperature,
            stream=True,
        )

        for chunk in stream:
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                yield delta["content"]

    def unload(self):
        """Free GPU/CPU memory."""
        if self._llm is not None:
            del self._llm
            self._llm = None
            self._model_loaded = False
            gc.collect()
            logger.info("Model unloaded from memory")

    @staticmethod
    def list_downloaded_models(settings: Optional[Settings] = None) -> list[Path]:
        """List all downloaded model files."""
        s = settings or get_settings()
        return list(s.models_dir.glob("*.gguf"))

    @staticmethod
    def gpu_memory_estimate(n_layers_gpu: int, model_size_gb: float = 4.0) -> dict:
        """Rough VRAM estimate for planning."""
        layer_vram = (model_size_gb / 32) * n_layers_gpu  # approximate
        return {
            "model_vram_gb": round(layer_vram, 2),
            "overhead_gb": 0.5,
            "total_estimated_gb": round(layer_vram + 0.5, 2),
            "fits_in_6gb": (layer_vram + 0.5) < 6.0
        }
