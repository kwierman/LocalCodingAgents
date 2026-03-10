"""
RAG Pipeline
============
Retrieval-Augmented Generation for local codebases.

Architecture:
  - Embeddings: BAAI/bge-small-en (CPU, 133MB)
  - Vector DB:  ChromaDB (local, persistent)
  - Chunking:   Code-aware splitting by file type

Optimized to run entirely on CPU to leave GPU free for the LLM.
"""

import os
import hashlib
from pathlib import Path
from typing import Optional, List, Dict, Any
from loguru import logger

from ..config.settings import Settings, get_settings


class CodeAwareChunker:
    """Splits code files intelligently by functions/classes."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 150):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str, file_ext: str = ".txt") -> List[str]:
        """Split text into overlapping chunks."""
        if file_ext in {".py", ".js", ".ts", ".java", ".go", ".rs", ".cpp", ".c"}:
            return self._chunk_code(text)
        return self._chunk_generic(text)

    def _chunk_code(self, code: str) -> List[str]:
        """Try to split on function/class boundaries."""
        lines = code.split("\n")
        chunks = []
        current_chunk = []
        current_size = 0
        
        code_boundaries = {
            "def ", "class ", "async def ", "function ", "fn ", "func ",
            "public ", "private ", "protected ", "impl ", "struct "
        }
        
        for line in lines:
            stripped = line.strip()
            is_boundary = any(stripped.startswith(b) for b in code_boundaries)
            
            if is_boundary and current_size > self.chunk_size // 2:
                if current_chunk:
                    chunks.append("\n".join(current_chunk))
                # Keep overlap
                overlap_lines = current_chunk[-5:] if len(current_chunk) > 5 else current_chunk
                current_chunk = overlap_lines + [line]
                current_size = sum(len(l) for l in current_chunk)
            else:
                current_chunk.append(line)
                current_size += len(line)
                
                if current_size >= self.chunk_size:
                    chunks.append("\n".join(current_chunk))
                    overlap_lines = current_chunk[-5:] if len(current_chunk) > 5 else current_chunk
                    current_chunk = overlap_lines
                    current_size = sum(len(l) for l in current_chunk)
        
        if current_chunk:
            chunks.append("\n".join(current_chunk))
        
        return [c for c in chunks if c.strip()]

    def _chunk_generic(self, text: str) -> List[str]:
        """Simple overlapping chunks for prose/config files."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start += self.chunk_size - self.overlap
        return chunks


class RAGPipeline:
    """
    Full RAG pipeline for codebase retrieval.
    
    Example:
        rag = RAGPipeline()
        rag.index_directory("./my_project")
        
        results = rag.retrieve("how does authentication work?")
        for r in results:
            print(r['content'], r['metadata'])
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._embedder = None
        self._collection = None
        self._chunker = CodeAwareChunker(
            chunk_size=self.settings.rag.chunk_size,
            overlap=self.settings.rag.chunk_overlap,
        )

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = self._load_embedder()
        return self._embedder

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self._init_collection()
        return self._collection

    def _load_embedder(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("pip install sentence-transformers")
        
        cfg = self.settings.embedding
        logger.info(f"Loading embedding model: {cfg.model_name} (CPU)")
        model = SentenceTransformer(cfg.model_name, device=cfg.device)
        model.max_seq_length = cfg.max_seq_length
        logger.success("Embedding model ready")
        return model

    def _init_collection(self):
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError:
            raise ImportError("pip install chromadb")

        cfg = self.settings.rag
        client = chromadb.PersistentClient(
            path=cfg.vector_db_path,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        collection = client.get_or_create_collection(
            name=cfg.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"ChromaDB collection '{cfg.collection_name}' ready ({collection.count()} docs)")
        return collection

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        cfg = self.settings.embedding
        embeddings = self.embedder.encode(
            texts,
            batch_size=cfg.batch_size,
            normalize_embeddings=cfg.normalize_embeddings,
            show_progress_bar=len(texts) > 50,
        )
        return embeddings.tolist()

    def index_file(self, file_path: str, force: bool = False) -> int:
        """Index a single file. Returns number of chunks added."""
        path = Path(file_path)
        ext = path.suffix.lower()
        
        if ext not in self.settings.rag.supported_extensions:
            return 0

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            logger.warning(f"Could not read {file_path}: {e}")
            return 0

        if not content.strip():
            return 0

        # Check if already indexed (by file hash)
        file_hash = hashlib.md5(content.encode()).hexdigest()
        doc_id_prefix = hashlib.md5(str(path.resolve()).encode()).hexdigest()[:8]

        # Remove old chunks for this file if re-indexing
        try:
            existing = self.collection.get(where={"file_path": str(path)})
            if existing["ids"] and not force:
                # Check if content changed
                if existing["metadatas"] and existing["metadatas"][0].get("file_hash") == file_hash:
                    return 0  # Already up to date
            if existing["ids"]:
                self.collection.delete(ids=existing["ids"])
        except Exception:
            pass

        chunks = self._chunker.chunk_text(content, ext)
        if not chunks:
            return 0

        ids = [f"{doc_id_prefix}_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "file_path": str(path),
                "file_name": path.name,
                "file_ext": ext,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "file_hash": file_hash,
            }
            for i in range(len(chunks))
        ]

        embeddings = self._embed(chunks)

        # Batch upsert
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            self.collection.upsert(
                ids=ids[i:i+batch_size],
                documents=chunks[i:i+batch_size],
                embeddings=embeddings[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size],
            )

        return len(chunks)

    def index_directory(
        self,
        directory: str,
        recursive: bool = True,
        exclude_dirs: Optional[List[str]] = None,
        force: bool = False,
    ) -> Dict[str, int]:
        """
        Index an entire directory.
        
        Returns: {"files_indexed": N, "chunks_added": M, "files_skipped": K}
        """
        exclude_dirs = exclude_dirs or [
            ".git", "__pycache__", "node_modules", ".venv", "venv",
            "dist", "build", ".mypy_cache", ".pytest_cache", "*.egg-info"
        ]
        
        path = Path(directory)
        if not path.exists():
            raise ValueError(f"Directory not found: {directory}")

        pattern = "**/*" if recursive else "*"
        all_files = [
            f for f in path.glob(pattern)
            if f.is_file()
            and not any(ex in f.parts for ex in exclude_dirs)
            and f.suffix.lower() in self.settings.rag.supported_extensions
        ]

        logger.info(f"Found {len(all_files)} indexable files in {directory}")

        stats = {"files_indexed": 0, "chunks_added": 0, "files_skipped": 0}
        
        for file_path in all_files:
            n_chunks = self.index_file(str(file_path), force=force)
            if n_chunks > 0:
                stats["files_indexed"] += 1
                stats["chunks_added"] += n_chunks
            else:
                stats["files_skipped"] += 1

        logger.success(
            f"Indexed {stats['files_indexed']} files | "
            f"{stats['chunks_added']} chunks | "
            f"{stats['files_skipped']} skipped (up-to-date or empty)"
        )
        return stats

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_ext: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant code chunks for a query.
        
        Returns list of {"content": str, "metadata": dict, "score": float}
        """
        k = top_k or self.settings.rag.top_k
        
        query_embedding = self._embed([query])[0]
        
        where_filter = None
        if filter_ext:
            where_filter = {"file_ext": filter_ext}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, max(1, self.collection.count())),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = 1 - dist  # Convert cosine distance to similarity
            if score >= self.settings.rag.min_relevance_score:
                output.append({
                    "content": doc,
                    "metadata": meta,
                    "score": round(score, 4),
                })

        return sorted(output, key=lambda x: x["score"], reverse=True)

    def format_context(self, results: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks as a context string for prompts."""
        if not results:
            return "No relevant context found."
        
        parts = []
        for i, r in enumerate(results, 1):
            meta = r["metadata"]
            parts.append(
                f"[{i}] {meta.get('file_name', 'unknown')} "
                f"(relevance: {r['score']:.2f})\n"
                f"```{meta.get('file_ext', '').lstrip('.')}\n"
                f"{r['content']}\n"
                f"```"
            )
        return "\n\n".join(parts)

    def stats(self) -> Dict[str, Any]:
        """Return index statistics."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": self.settings.rag.collection_name,
            "vector_db_path": self.settings.rag.vector_db_path,
            "embedding_model": self.settings.embedding.model_name,
        }

    def clear(self):
        """Clear the entire vector index."""
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        
        client = chromadb.PersistentClient(
            path=self.settings.rag.vector_db_path,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        client.delete_collection(self.settings.rag.collection_name)
        self._collection = None
        logger.warning("Vector index cleared")
