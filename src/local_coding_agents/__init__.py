"""
Local Agent Framework
=====================
Multi-agent coding framework optimized for 6GB GPU local hardware.

Agents:
  - OrchestratorAgent: Routes tasks and manages agent lifecycle
  - CoderAgent: Writes, refactors, and explains code
  - ReviewerAgent: Reviews code for bugs, style, security
  - RAGAgent: Retrieves context from your codebase
  - DebuggerAgent: Analyzes errors and proposes fixes
  - DocAgent: Generates documentation

Usage:
    from local_agent_framework import AgentOrchestrator, RAGPipeline
    
    rag = RAGPipeline()
    rag.index_directory("./my_project")
    
    orchestrator = AgentOrchestrator(rag=rag)
    result = orchestrator.run("Write a FastAPI endpoint for user login")
"""

from .agents.orchestrator import AgentOrchestrator
from .agents.coder import CoderAgent
from .agents.reviewer import ReviewerAgent
from .agents.debugger import DebuggerAgent
from .agents.doc_agent import DocAgent
from .rag.pipeline import RAGPipeline
from .models.loader import ModelLoader
from .config.settings import Settings

__version__ = "1.0.0"
__all__ = [
    "AgentOrchestrator",
    "CoderAgent",
    "ReviewerAgent",
    "DebuggerAgent",
    "DocAgent",
    "RAGPipeline",
    "ModelLoader",
    "Settings",
]
