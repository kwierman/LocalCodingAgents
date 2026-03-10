"""
Orchestrator Agent
==================
Routes tasks to specialized agents and manages the agent pipeline.

The orchestrator:
1. Analyzes the user's request
2. Enriches it with RAG context from the codebase
3. Routes to the right agent (or sequence of agents)
4. Combines results and presents final output
"""

import uuid
import time
from typing import Optional, List, Dict, Any
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import print as rprint

from .base import BaseAgent, AgentRole, AgentTask, AgentResult
from .coder import CoderAgent
from .reviewer import ReviewerAgent
from .debugger import DebuggerAgent
from .doc_agent import DocAgent
from ..rag.pipeline import RAGPipeline
from ..models.loader import ModelLoader
from ..config.settings import Settings, get_settings

console = Console()


class AgentOrchestrator:
    """
    Multi-agent orchestrator for coding tasks.
    
    Routes tasks intelligently:
      - Code generation → CoderAgent → ReviewerAgent
      - Bug reports → DebuggerAgent → ReviewerAgent  
      - Documentation → DocAgent
      - Questions → RAG retrieval + CoderAgent (explain mode)
      
    Example:
        orchestrator = AgentOrchestrator()
        result = orchestrator.run("Write a Redis cache decorator for Python functions")
        print(result.content)
        
    With RAG:
        rag = RAGPipeline()
        rag.index_directory("./my_project")
        orchestrator = AgentOrchestrator(rag=rag)
        result = orchestrator.run("Add rate limiting to the existing auth endpoints")
    """

    ROUTING_RULES = {
        "code": ["coder", "reviewer"],
        "debug": ["debugger", "reviewer"],
        "review": ["reviewer"],
        "doc": ["doc"],
        "explain": ["coder"],
        "refactor": ["coder", "reviewer"],
    }

    def __init__(
        self,
        rag: Optional[RAGPipeline] = None,
        settings: Optional[Settings] = None,
        auto_review: bool = True,
        verbose: bool = True,
    ):
        self.settings = settings or get_settings()
        self.rag = rag
        self.auto_review = auto_review
        self.verbose = verbose
        
        # Shared model loader (avoids loading model multiple times)
        self.model_loader = ModelLoader(self.settings)
        
        # Initialize all agents with shared model
        self._agents: Dict[str, BaseAgent] = {
            "coder": CoderAgent(self.model_loader, self.settings),
            "reviewer": ReviewerAgent(self.model_loader, self.settings),
            "debugger": DebuggerAgent(self.model_loader, self.settings),
            "doc": DocAgent(self.model_loader, self.settings),
        }
        
        self.history: List[Dict[str, Any]] = []

    def run(
        self,
        request: str,
        language: str = "python",
        files: Optional[List[str]] = None,
        use_rag: bool = True,
        pipeline: Optional[List[str]] = None,
    ) -> AgentResult:
        """
        Process a coding request through the agent pipeline.
        
        Args:
            request: Natural language description of the task
            language: Target programming language
            files: Optional list of file paths to include as context
            use_rag: Whether to retrieve context from indexed codebase
            pipeline: Override automatic routing with explicit agent list
            
        Returns:
            AgentResult with the final output
        """
        task_id = str(uuid.uuid4())[:8]
        
        if self.verbose:
            console.print(Panel(
                f"[bold cyan]Task:[/bold cyan] {request}\n"
                f"[dim]Language: {language} | Task ID: {task_id}[/dim]",
                title="🤖 Local Agent Framework",
                border_style="cyan"
            ))

        # Step 1: RAG retrieval
        rag_context = ""
        if use_rag and self.rag:
            rag_context = self._retrieve_context(request)

        # Step 2: Determine pipeline
        agent_pipeline = pipeline or self._route(request)
        
        if self.verbose:
            console.print(f"[dim]Pipeline: {' → '.join(a.upper() for a in agent_pipeline)}[/dim]\n")

        # Step 3: Build initial task
        task = AgentTask(
            task_id=task_id,
            description=request,
            context=rag_context,
            language=language,
            files=files or [],
        )

        # Step 4: Run through pipeline
        result = None
        for agent_name in agent_pipeline:
            agent = self._agents.get(agent_name)
            if not agent:
                logger.warning(f"Unknown agent: {agent_name}, skipping")
                continue

            result = self._run_agent(agent, task)
            
            # Pass output to next agent as context
            if result and result.content:
                task = AgentTask(
                    task_id=task_id,
                    description=result.content,  # Next agent sees prior output
                    context=rag_context,
                    language=language,
                    files=files or [],
                )

        if result is None:
            result = AgentResult(
                agent_name="orchestrator",
                task_id=task_id,
                success=False,
                content="No agents produced output.",
            )

        # Step 5: Display and record
        if self.verbose:
            self._display_result(result)

        self.history.append({
            "task_id": task_id,
            "request": request,
            "pipeline": agent_pipeline,
            "result": result,
        })

        return result

    def run_pipeline(
        self,
        request: str,
        steps: List[str],
        language: str = "python",
    ) -> List[AgentResult]:
        """Run a custom explicit multi-step pipeline, collecting all results."""
        results = []
        context = ""
        
        if self.rag:
            context = self._retrieve_context(request)
        
        current_input = request
        for step in steps:
            agent = self._agents.get(step)
            if not agent:
                continue
            
            task = AgentTask(
                task_id=str(uuid.uuid4())[:8],
                description=current_input,
                context=context,
                language=language,
            )
            result = self._run_agent(agent, task)
            results.append(result)
            
            if result.content:
                current_input = result.content
        
        return results

    def _route(self, request: str) -> List[str]:
        """Determine which agents to invoke based on request content."""
        req_lower = request.lower()
        
        # Debug/error patterns
        if any(w in req_lower for w in [
            "error", "exception", "traceback", "bug", "fix", "crash",
            "broken", "not working", "fails", "failure"
        ]):
            return self.ROUTING_RULES["debug"]
        
        # Documentation patterns
        if any(w in req_lower for w in [
            "document", "docstring", "readme", "docs", "api doc", "comment"
        ]):
            return self.ROUTING_RULES["doc"]
        
        # Explanation patterns
        if any(w in req_lower for w in [
            "explain", "what does", "how does", "understand", "what is"
        ]):
            return self.ROUTING_RULES["explain"]
        
        # Refactor patterns
        if any(w in req_lower for w in [
            "refactor", "improve", "optimize", "clean", "restructure"
        ]):
            pipeline = self.ROUTING_RULES["refactor"]
            return pipeline if self.auto_review else ["coder"]
        
        # Review patterns
        if any(w in req_lower for w in [
            "review", "check", "audit", "security check", "code quality"
        ]):
            return self.ROUTING_RULES["review"]
        
        # Default: write code + review
        pipeline = self.ROUTING_RULES["code"]
        return pipeline if self.auto_review else ["coder"]

    def _retrieve_context(self, query: str) -> str:
        """Retrieve relevant context from RAG pipeline."""
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[dim]Retrieving context from codebase...[/dim]"),
                transient=True,
                console=console,
            ) as progress:
                progress.add_task("rag", total=None)
                results = self.rag.retrieve(query)
            
            if results:
                if self.verbose:
                    console.print(f"[dim]📚 Retrieved {len(results)} relevant chunks from codebase[/dim]")
                return self.rag.format_context(results)
        except Exception as e:
            logger.warning(f"RAG retrieval failed: {e}")
        return ""

    def _run_agent(self, agent: BaseAgent, task: AgentTask) -> AgentResult:
        """Run a single agent with progress display."""
        agent_label = agent.name.replace("Agent", "")
        
        with Progress(
            SpinnerColumn(),
            TextColumn(f"[bold]{agent_label}[/bold] thinking..."),
            transient=True,
            console=console,
        ) as progress:
            progress.add_task(agent_label, total=None)
            try:
                result = agent.run(task)
                if self.verbose:
                    elapsed = f"{result.elapsed_seconds:.1f}s"
                    console.print(f"[green]✓[/green] {agent_label} completed in {elapsed}")
                return result
            except Exception as e:
                logger.error(f"Agent {agent_label} failed: {e}")
                return AgentResult(
                    agent_name=agent.name,
                    task_id=task.task_id,
                    success=False,
                    content=f"Agent failed: {str(e)}",
                )

    def _display_result(self, result: AgentResult):
        """Pretty-print the final result."""
        console.print()
        console.print(Panel(
            Markdown(result.content),
            title=f"[bold green]Result from {result.agent_name}[/bold green]",
            border_style="green",
        ))

    def chat(self, language: str = "python"):
        """Interactive chat session with the agent system."""
        console.print(Panel(
            "[bold]Local Agent Framework - Interactive Mode[/bold]\n"
            "Commands: [dim]exit[/dim] | [dim]rag index <dir>[/dim] | [dim]rag stats[/dim] | [dim]clear history[/dim]",
            border_style="blue"
        ))
        
        while True:
            try:
                user_input = console.input("\n[bold blue]You:[/bold blue] ").strip()
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Goodbye![/dim]")
                break
            
            if not user_input:
                continue
            
            if user_input.lower() in ("exit", "quit", "q"):
                console.print("[dim]Goodbye![/dim]")
                break
            
            if user_input.lower().startswith("rag index "):
                directory = user_input[10:].strip()
                if self.rag:
                    stats = self.rag.index_directory(directory)
                    console.print(f"[green]Indexed: {stats}[/green]")
                else:
                    console.print("[yellow]RAG not initialized. Create with RAGPipeline()[/yellow]")
                continue
            
            if user_input.lower() == "rag stats":
                if self.rag:
                    console.print(self.rag.stats())
                continue
            
            if user_input.lower() == "clear history":
                self.history.clear()
                console.print("[dim]History cleared[/dim]")
                continue
            
            self.run(user_input, language=language)

    def add_agent(self, name: str, agent: BaseAgent):
        """Register a custom agent."""
        self._agents[name] = agent
        logger.info(f"Registered custom agent: {name}")

    def get_history(self) -> List[Dict[str, Any]]:
        return self.history
