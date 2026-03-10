#!/usr/bin/env python3
"""
Example: Local Agent Framework Usage
=====================================

This script demonstrates the framework's capabilities.
Run this AFTER downloading a model with: lagent download-model
"""

from local_agent_framework import AgentOrchestrator, RAGPipeline
from local_agent_framework.config.settings import Settings, ModelConfig


def example_basic():
    """Basic usage - single task, no RAG."""
    print("=" * 60)
    print("Example 1: Basic Code Generation")
    print("=" * 60)
    
    orchestrator = AgentOrchestrator(verbose=True)
    
    result = orchestrator.run(
        request="Write a Python function that implements an LRU cache using OrderedDict",
        language="python",
        use_rag=False,
    )
    
    print(f"\nGenerated {len(result.code_blocks)} code block(s)")
    return result


def example_with_rag():
    """RAG-enhanced task - indexes a project directory first."""
    print("=" * 60)
    print("Example 2: RAG-Enhanced Generation")
    print("=" * 60)
    
    # Index current directory
    rag = RAGPipeline()
    stats = rag.index_directory(".", exclude_dirs=[".git", "__pycache__", "venv"])
    print(f"Indexed: {stats}")
    
    orchestrator = AgentOrchestrator(rag=rag, verbose=True)
    
    result = orchestrator.run(
        request="Based on the existing codebase, add a new agent called TestAgent that generates unit tests",
        language="python",
        use_rag=True,
    )
    return result


def example_debug():
    """Debug an error with the debugger agent."""
    print("=" * 60)
    print("Example 3: Debug an Error")
    print("=" * 60)
    
    orchestrator = AgentOrchestrator(verbose=True)
    
    buggy_code = """
def process_items(items):
    result = []
    for i in range(len(items) + 1):  # Bug: off-by-one
        result.append(items[i].upper())
    return result
    
# Error:
# IndexError: list index out of range
process_items(["hello", "world"])
"""
    
    result = orchestrator.run(
        request=f"Fix this bug:\n{buggy_code}",
        language="python",
        use_rag=False,
    )
    return result


def example_multi_step_pipeline():
    """Explicit multi-step pipeline."""
    print("=" * 60)
    print("Example 4: Custom Pipeline (Code → Review → Docs)")
    print("=" * 60)
    
    orchestrator = AgentOrchestrator(verbose=True)
    
    results = orchestrator.run_pipeline(
        request="Create a Python class for a thread-safe queue with priority support",
        steps=["coder", "reviewer", "doc"],
        language="python",
    )
    
    for i, r in enumerate(results):
        print(f"\nStep {i+1} ({r.agent_name}): {len(r.content)} chars, success={r.success}")
    
    return results


def example_custom_model():
    """Use a different model (e.g., Phi-3 Mini for faster responses)."""
    print("=" * 60)
    print("Example 5: Custom Model Config")
    print("=" * 60)
    
    settings = Settings()
    settings.model.model_name = "phi-3-mini-4k-instruct-q4.gguf"
    settings.model.n_gpu_layers = 20  # Fewer layers for smaller model
    settings.model.max_tokens = 1024
    
    orchestrator = AgentOrchestrator(settings=settings, auto_review=False)
    result = orchestrator.run(
        "Write a simple HTTP health check endpoint in Python",
        use_rag=False
    )
    return result


if __name__ == "__main__":
    import sys
    
    examples = {
        "1": ("Basic code generation", example_basic),
        "2": ("RAG-enhanced generation", example_with_rag),
        "3": ("Debug an error", example_debug),
        "4": ("Multi-step pipeline", example_multi_step_pipeline),
        "5": ("Custom model config", example_custom_model),
    }
    
    if len(sys.argv) > 1:
        ex = sys.argv[1]
        if ex in examples:
            name, fn = examples[ex]
            print(f"\nRunning: {name}\n")
            fn()
        else:
            print(f"Unknown example: {ex}. Choose from: {list(examples.keys())}")
    else:
        print("Local Agent Framework - Examples")
        print("\nAvailable examples:")
        for k, (name, _) in examples.items():
            print(f"  python examples.py {k}  →  {name}")
        print("\nRunning Example 1 (basic)...")
        example_basic()
