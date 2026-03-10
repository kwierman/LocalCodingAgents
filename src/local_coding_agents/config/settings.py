"""
Configuration & Settings
Optimized defaults for 6GB GPU hardware.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import yaml
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path.home() / ".local_agent_framework"
MODELS_DIR = BASE_DIR / "models"
VECTOR_DB_DIR = BASE_DIR / "vectordb"
LOGS_DIR = BASE_DIR / "logs"


@dataclass
class ModelConfig:
    """Model settings tuned for 6GB VRAM."""
    # Primary coding model (GGUF quantized - fits in 6GB)
    model_name: str = "deepseek-coder-6.7b-instruct.Q4_K_M.gguf"
    model_repo: str = "TheBloke/deepseek-coder-6.7B-instruct-GGUF"

    # Fallback smaller model
    fallback_model: str = "codellama-7b-instruct.Q4_K_M.gguf"
    fallback_repo: str = "TheBloke/CodeLlama-7B-Instruct-GGUF"

    # Inference settings for 6GB GPU
    n_gpu_layers: int = 28          # Offload 28 layers to GPU (tune per model)
    n_ctx: int = 4096               # Context window
    n_batch: int = 512              # Batch size for prompt processing
    max_tokens: int = 2048          # Max tokens per response
    temperature: float = 0.1        # Low temp for code generation
    top_p: float = 0.9
    repeat_penalty: float = 1.1

    # Memory optimization
    use_mmap: bool = True           # Memory-mapped files
    use_mlock: bool = False         # Lock model in RAM (disable to save memory)
    n_threads: int = 8              # CPU threads for non-GPU layers
    verbose: bool = False


@dataclass
class EmbeddingConfig:
    """Embedding model - runs on CPU to save GPU memory."""
    model_name: str = "BAAI/bge-small-en-v1.5"  # 133MB, very efficient
    device: str = "cpu"                            # Keep on CPU
    batch_size: int = 32
    max_seq_length: int = 512
    normalize_embeddings: bool = True


@dataclass
class RAGConfig:
    """RAG pipeline configuration."""
    vector_db_path: str = str(VECTOR_DB_DIR)
    collection_name: str = "codebase"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5                   # Number of retrieved chunks
    min_relevance_score: float = 0.3
    
    # Supported file types for indexing
    supported_extensions: list = field(default_factory=lambda: [
        ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go",
        ".rs", ".cpp", ".c", ".h", ".cs", ".rb", ".php",
        ".md", ".txt", ".yaml", ".yml", ".json", ".toml",
        ".sh", ".dockerfile", ".sql"
    ])


@dataclass
class AgentConfig:
    """Multi-agent system configuration."""
    max_iterations: int = 5          # Max agent reasoning steps
    agent_timeout: int = 120         # Seconds before agent timeout
    enable_code_execution: bool = False  # Safety: disable by default
    enable_file_write: bool = False      # Safety: disable by default
    
    # Which agents are active
    active_agents: list = field(default_factory=lambda: [
        "orchestrator", "coder", "reviewer", "debugger", "doc", "rag"
    ])


@dataclass
class Settings:
    """Master settings object."""
    model: ModelConfig = field(default_factory=ModelConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    agents: AgentConfig = field(default_factory=AgentConfig)
    
    models_dir: Path = MODELS_DIR
    logs_dir: Path = LOGS_DIR
    log_level: str = "INFO"

    def __post_init__(self):
        # Create directories
        for d in [BASE_DIR, MODELS_DIR, VECTOR_DB_DIR, LOGS_DIR]:
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_yaml(cls, path: str) -> "Settings":
        with open(path) as f:
            data = yaml.safe_load(f)
        settings = cls()
        if "model" in data:
            for k, v in data["model"].items():
                setattr(settings.model, k, v)
        if "rag" in data:
            for k, v in data["rag"].items():
                setattr(settings.rag, k, v)
        if "agents" in data:
            for k, v in data["agents"].items():
                setattr(settings.agents, k, v)
        return settings

    def to_yaml(self, path: str):
        data = {
            "model": self.model.__dict__,
            "embedding": self.embedding.__dict__,
            "rag": self.rag.__dict__,
            "agents": self.agents.__dict__,
        }
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)

    @property
    def model_path(self) -> Path:
        return self.models_dir / self.model.model_name


# Singleton
_settings: Optional[Settings] = None

def get_settings(config_path: Optional[str] = None) -> Settings:
    global _settings
    if _settings is None:
        if config_path and Path(config_path).exists():
            _settings = Settings.from_yaml(config_path)
        else:
            _settings = Settings()
    return _settings
