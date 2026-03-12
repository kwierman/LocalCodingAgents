"""
Tests for Local Agent Framework
================================
Run: pytest tests/ -v
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from local_coding_agents.config.settings import Settings
from local_coding_agents.rag.pipeline import RAGPipeline, CodeAwareChunker
from local_coding_agents.agents.base import AgentTask, AgentResult
from local_coding_agents.agents.orchestrator import AgentOrchestrator


# ── Config Tests ─────────────────────────────────────────────


class TestSettings:
    def test_default_settings(self):
        s = Settings()
        assert s.model.n_gpu_layers == 28
        assert s.model.n_ctx == 4096
        assert s.embedding.device == "cpu"
        assert s.rag.top_k == 5

    def test_model_path(self, tmp_path):
        s = Settings()
        s.models_dir = tmp_path
        assert s.model_path == tmp_path / s.model.model_name

    def test_yaml_roundtrip(self, tmp_path):
        s = Settings()
        s.model.temperature = 0.5
        yaml_path = str(tmp_path / "config.yaml")
        s.to_yaml(yaml_path)
        s2 = Settings.from_yaml(yaml_path)
        assert s2.model.temperature == 0.5


# ── Chunker Tests ─────────────────────────────────────────────


class TestCodeAwareChunker:
    def test_chunk_python(self):
        code = '''
def foo():
    """First function."""
    return 1

def bar():
    """Second function."""
    return 2

class MyClass:
    def method(self):
        pass
'''
        chunker = CodeAwareChunker(chunk_size=50, overlap=10)
        chunks = chunker.chunk_text(code, ".py")
        assert len(chunks) >= 1
        assert all(isinstance(c, str) for c in chunks)
        assert all(c.strip() for c in chunks)

    def test_chunk_generic(self):
        text = "A" * 3000
        chunker = CodeAwareChunker(chunk_size=1000, overlap=100)
        chunks = chunker.chunk_text(text, ".txt")
        assert len(chunks) >= 2
        assert all(len(c) <= 1100 for c in chunks)  # Allow slight overage

    def test_empty_input(self):
        chunker = CodeAwareChunker()
        chunks = chunker.chunk_text("", ".py")
        assert chunks == []


# ── RAG Tests ─────────────────────────────────────────────────


class TestRAGPipeline:
    @pytest.fixture
    def rag(self, tmp_path):
        settings = Settings()
        settings.rag.vector_db_path = str(tmp_path / "vectordb")
        settings.rag.collection_name = "test"

        rag = RAGPipeline(settings)

        # Mock embedder
        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = np.array([[0.1] * 384])  # 384-dim vectors
        rag._embedder = mock_embedder

        return rag

    def test_index_file(self, rag, tmp_path):
        test_file = tmp_path / "test.py"
        test_file.write_text("def hello():\n    return 'world'\n")

        n = rag.index_file(str(test_file))
        assert n >= 1

    def test_format_context_empty(self, rag):
        ctx = rag.format_context([])
        assert "No relevant" in ctx

    def test_format_context_with_results(self, rag):
        results = [
            {
                "content": "def foo(): pass",
                "metadata": {"file_name": "test.py", "file_ext": ".py"},
                "score": 0.9,
            },
        ]
        ctx = rag.format_context(results)
        assert "test.py" in ctx
        assert "0.90" in ctx

    def test_stats(self, rag):
        stats = rag.stats()
        assert "total_chunks" in stats
        assert "collection_name" in stats


# ── Agent Tests ───────────────────────────────────────────────


class TestAgentRouting:
    @pytest.fixture
    def orchestrator(self):
        # Mock model loader to avoid loading real model
        mock_loader = MagicMock()
        mock_loader.generate.return_value = (
            "Mock response\n```python\nprint('hello')\n```"
        )

        orch = AgentOrchestrator(rag=None, verbose=False)
        orch.model_loader = mock_loader

        # Patch all agents to use mock loader
        for agent in orch._agents.values():
            agent.model_loader = mock_loader

        return orch

    def test_route_debug(self, orchestrator):
        pipeline = orchestrator._route("fix this error: IndexError on line 5")
        assert "debugger" in pipeline

    def test_route_docs(self, orchestrator):
        pipeline = orchestrator._route("generate docstrings for my class")
        assert "doc" in pipeline

    def test_route_explain(self, orchestrator):
        pipeline = orchestrator._route("explain how this function works")
        assert "coder" in pipeline

    def test_route_refactor(self, orchestrator):
        pipeline = orchestrator._route("refactor this to be more readable")
        assert "coder" in pipeline
        assert "reviewer" in pipeline

    def test_route_default_code(self, orchestrator):
        pipeline = orchestrator._route("write a binary search function")
        assert "coder" in pipeline

    def test_agent_result_extract_code(self):
        result = AgentResult(
            agent_name="CoderAgent",
            task_id="test123",
            success=True,
            content="Here's the code:\n```python\ndef foo():\n    return 42\n```\nDone.",
        )
        code = result.extract_code()
        assert len(code) == 1
        assert "def foo" in code[0]


# ── Integration-style test ────────────────────────────────────


class TestAgentTask:
    def test_task_creation(self):
        task = AgentTask(
            task_id="abc123",
            description="Write a sorting function",
            language="python",
        )
        assert task.task_id == "abc123"
        assert task.context == ""
        assert task.files == []
