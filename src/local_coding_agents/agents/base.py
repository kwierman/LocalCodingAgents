"""
Base Agent
==========
Abstract base class for all agents in the framework.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum
import time
from loguru import logger

from ..models.loader import ModelLoader
from ..config.settings import Settings, get_settings


class AgentRole(str, Enum):
    ORCHESTRATOR = "orchestrator"
    CODER = "coder"
    REVIEWER = "reviewer"
    DEBUGGER = "debugger"
    DOC = "doc"
    RAG = "rag"


@dataclass
class AgentMessage:
    """A message passed between agents."""
    role: str               # "user", "assistant", "system", "tool"
    content: str
    agent_name: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class AgentTask:
    """A task assigned to an agent."""
    task_id: str
    description: str
    context: str = ""           # RAG context or prior agent output
    language: str = "python"    # Target programming language
    files: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    """Result returned by an agent."""
    agent_name: str
    task_id: str
    success: bool
    content: str
    code_blocks: List[str] = field(default_factory=list)
    files_modified: List[str] = field(default_factory=list)
    next_agent: Optional[str] = None   # Suggest next agent in pipeline
    metadata: Dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def extract_code(self) -> List[str]:
        """Extract fenced code blocks from content."""
        import re
        pattern = r"```(?:\w+)?\n(.*?)```"
        return re.findall(pattern, self.content, re.DOTALL)


class BaseAgent(ABC):
    """
    Abstract base for all coding agents.
    
    Each agent has a specific role and system prompt.
    Agents communicate through AgentTask and AgentResult objects.
    """

    def __init__(
        self,
        model_loader: Optional[ModelLoader] = None,
        settings: Optional[Settings] = None,
    ):
        self.settings = settings or get_settings()
        self.model_loader = model_loader or ModelLoader(self.settings)
        self.name = self.__class__.__name__
        self.history: List[AgentMessage] = []

    @property
    @abstractmethod
    def role(self) -> AgentRole:
        pass

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        pass

    @abstractmethod
    def run(self, task: AgentTask) -> AgentResult:
        pass

    def _generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Call the LLM with this agent's system prompt."""
        start = time.time()
        try:
            response = self.model_loader.generate(
                prompt=prompt,
                system_prompt=self.system_prompt,
                max_tokens=max_tokens,
            )
            elapsed = time.time() - start
            logger.debug(f"{self.name} generated response in {elapsed:.1f}s")
            return response
        except Exception as e:
            logger.error(f"{self.name} generation failed: {e}")
            raise

    def _build_task_prompt(self, task: AgentTask, extra: str = "") -> str:
        """Build a prompt from a task, optionally with RAG context."""
        parts = []
        
        if task.context:
            parts.append(f"## Relevant Context\n{task.context}\n")
        
        parts.append(f"## Task\n{task.description}")
        
        if task.language:
            parts.append(f"\nProgramming Language: {task.language}")
        
        if extra:
            parts.append(f"\n{extra}")
        
        return "\n\n".join(parts)

    def log(self, msg: str, level: str = "info"):
        getattr(logger, level)(f"[{self.name}] {msg}")
