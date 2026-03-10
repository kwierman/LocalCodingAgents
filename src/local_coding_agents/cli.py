"""
CLI Interface
=============
Command-line tool for the Local Agent Framework.

Usage:
    lagent chat                          # Interactive session
    lagent run "write a binary search"   # Single task
    lagent index ./my_project            # Index codebase for RAG
    lagent download-model                # Download default model
    lagent config                        # Show/edit config
    lagent gpu-check                     # Check GPU compatibility
"""

import sys
import typer
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

app = typer.Typer(
    name="lagent",
    help="🤖 Local Multi-Agent Coding Framework",
    add_completion=False,
)
console = Console()


def _get_orchestrator(config: Optional[str] = None, with_rag: bool = True):
    """Build orchestrator, optionally with RAG."""
    from local_agent_framework import AgentOrchestrator, RAGPipeline
    from local_agent_framework.config.settings import get_settings
    
    settings = get_settings(config)
    
    rag = None
    if with_rag:
        try:
            rag = RAGPipeline(settings)
            if rag.collection.count() == 0:
                rag = None  # No data indexed yet
        except Exception:
            rag = None
    
    return AgentOrchestrator(rag=rag, settings=settings)


@app.command()
def chat(
    language: str = typer.Option("python", "--lang", "-l", help="Default programming language"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Path to config YAML"),
    no_rag: bool = typer.Option(False, "--no-rag", help="Disable RAG retrieval"),
):
    """Start an interactive chat session with the agent system."""
    orchestrator = _get_orchestrator(config, with_rag=not no_rag)
    orchestrator.chat(language=language)


@app.command()
def run(
    request: str = typer.Argument(..., help="The coding task to perform"),
    language: str = typer.Option("python", "--lang", "-l"),
    config: Optional[str] = typer.Option(None, "--config", "-c"),
    pipeline: Optional[str] = typer.Option(None, "--pipeline", "-p", help="e.g. 'coder,reviewer'"),
    no_rag: bool = typer.Option(False, "--no-rag"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Save result to file"),
):
    """Run a single coding task."""
    orchestrator = _get_orchestrator(config, with_rag=not no_rag)
    
    pipe_list = pipeline.split(",") if pipeline else None
    result = orchestrator.run(request, language=language, pipeline=pipe_list)
    
    if output:
        Path(output).write_text(result.content)
        console.print(f"[green]Result saved to {output}[/green]")
    
    if not result.success:
        raise typer.Exit(1)


@app.command()
def index(
    directory: str = typer.Argument(".", help="Directory to index"),
    config: Optional[str] = typer.Option(None, "--config", "-c"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-index all files"),
    exclude: Optional[str] = typer.Option(None, "--exclude", help="Comma-separated dirs to exclude"),
):
    """Index a codebase directory for RAG retrieval."""
    from local_agent_framework import RAGPipeline
    from local_agent_framework.config.settings import get_settings
    
    settings = get_settings(config)
    rag = RAGPipeline(settings)
    
    exclude_dirs = exclude.split(",") if exclude else None
    
    with console.status(f"[bold]Indexing {directory}...[/bold]"):
        stats = rag.index_directory(directory, exclude_dirs=exclude_dirs, force=force)
    
    table = Table(title="Indexing Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    for k, v in stats.items():
        table.add_row(k.replace("_", " ").title(), str(v))
    console.print(table)


@app.command()
def rag_stats(
    config: Optional[str] = typer.Option(None, "--config", "-c"),
):
    """Show RAG index statistics."""
    from local_agent_framework import RAGPipeline
    from local_agent_framework.config.settings import get_settings
    
    settings = get_settings(config)
    rag = RAGPipeline(settings)
    stats = rag.stats()
    
    table = Table(title="RAG Index Statistics")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")
    for k, v in stats.items():
        table.add_row(k, str(v))
    console.print(table)


@app.command()
def download_model(
    repo: Optional[str] = typer.Option(None, "--repo", help="HuggingFace repo ID"),
    filename: Optional[str] = typer.Option(None, "--file", help="GGUF filename to download"),
    config: Optional[str] = typer.Option(None, "--config", "-c"),
):
    """Download a GGUF model from HuggingFace."""
    from local_agent_framework.config.settings import get_settings
    
    settings = get_settings(config)
    
    repo = repo or settings.model.model_repo
    filename = filename or settings.model.model_name
    dest = settings.models_dir / filename
    
    console.print(Panel(
        f"[bold]Downloading Model[/bold]\n"
        f"Repo: {repo}\n"
        f"File: {filename}\n"
        f"Destination: {dest}",
        border_style="blue"
    ))
    
    try:
        from huggingface_hub import hf_hub_download
        
        with console.status("[bold]Downloading... (this may take a while)[/bold]"):
            path = hf_hub_download(
                repo_id=repo,
                filename=filename,
                local_dir=str(settings.models_dir),
            )
        console.print(f"[green]✓ Model downloaded to: {path}[/green]")
    except ImportError:
        console.print("[red]Install huggingface_hub: pip install huggingface-hub[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Download failed: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def gpu_check():
    """Check GPU availability and memory for model compatibility."""
    console.print(Panel("[bold]GPU & System Check[/bold]", border_style="blue"))
    
    # Check GPU
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                name, total, free = line.split(", ")
                console.print(f"[green]GPU: {name.strip()}[/green]")
                console.print(f"  Total VRAM: {total.strip()}")
                console.print(f"  Free VRAM:  {free.strip()}")
        else:
            console.print("[yellow]No NVIDIA GPU detected - will use CPU inference[/yellow]")
    except FileNotFoundError:
        console.print("[yellow]nvidia-smi not found - CPU mode only[/yellow]")
    
    # Model recommendations table
    table = Table(title="\nRecommended Models for 6GB VRAM")
    table.add_column("Model", style="cyan")
    table.add_column("Size", style="white")
    table.add_column("VRAM (Q4)", style="yellow")
    table.add_column("Strengths", style="green")
    
    models = [
        ("DeepSeek Coder 6.7B Q4_K_M", "~4.0GB", "~4.5GB", "Best for coding [RECOMMENDED]"),
        ("CodeLlama 7B Q4_K_M", "~4.1GB", "~4.5GB", "Code + instruction following"),
        ("Mistral 7B Q4_K_M", "~4.1GB", "~4.5GB", "General purpose coding"),
        ("Phi-3 Mini 3.8B Q4", "~2.3GB", "~2.8GB", "Fast, fits easily, lighter tasks"),
        ("CodeLlama 13B Q4_K_M", "~7.9GB", "~8.5GB", "Higher quality (needs >8GB)"),
    ]
    
    for m in models:
        table.add_row(*m)
    console.print(table)


@app.command()  
def show_config(
    config: Optional[str] = typer.Option(None, "--config", "-c"),
    save: Optional[str] = typer.Option(None, "--save", help="Save default config to file"),
):
    """Show current configuration."""
    from local_agent_framework.config.settings import get_settings
    import yaml
    
    settings = get_settings(config)
    
    if save:
        settings.to_yaml(save)
        console.print(f"[green]Config saved to {save}[/green]")
        return
    
    data = {
        "model": settings.model.__dict__,
        "embedding": settings.embedding.__dict__,
        "rag": settings.rag.__dict__,
        "agents": settings.agents.__dict__,
    }
    console.print_json(data=data)


if __name__ == "__main__":
    app()
