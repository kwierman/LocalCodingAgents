"""
Doc Agent
=========
Generates documentation: docstrings, READMEs, API docs.
"""

import re
import time
from .base import BaseAgent, AgentRole, AgentTask, AgentResult


class DocAgent(BaseAgent):
    """Generates high-quality documentation for code."""

    @property
    def role(self) -> AgentRole:
        return AgentRole.DOC

    @property
    def system_prompt(self) -> str:
        return """You are a technical writer and documentation expert specializing in developer documentation.

Documentation Standards:
- Python: Google-style or NumPy-style docstrings with Args/Returns/Raises/Example sections
- JavaScript/TypeScript: JSDoc with @param, @returns, @throws, @example
- README: Clear structure with badges, installation, quick start, API reference, contributing

Your output should:
1. Be accurate to the actual code behavior
2. Include concrete usage examples
3. Document all parameters, return types, and exceptions
4. Explain the WHY, not just the WHAT
5. Be readable by both beginners and experienced developers

Output appropriate documentation based on the request type:
- For functions/classes: Add inline docstrings
- For modules/packages: Generate module-level docs
- For APIs: OpenAPI-style descriptions
- For projects: Full README.md with sections"""

    def run(self, task: AgentTask) -> AgentResult:
        self.log(f"Generating docs for: {task.task_id}")
        start = time.time()

        prompt = self._build_doc_prompt(task)
        response = self._generate(prompt, max_tokens=3000)
        code_blocks = re.findall(r"```(?:\w+)?\n(.*?)```", response, re.DOTALL)

        return AgentResult(
            agent_name=self.name,
            task_id=task.task_id,
            success=True,
            content=response,
            code_blocks=code_blocks,
            elapsed_seconds=time.time() - start,
            metadata={"doc_type": self._detect_doc_type(task.description)}
        )

    def _detect_doc_type(self, desc: str) -> str:
        desc_lower = desc.lower()
        if "readme" in desc_lower:
            return "readme"
        elif "api" in desc_lower:
            return "api"
        elif "class" in desc_lower or "function" in desc_lower or "method" in desc_lower:
            return "docstring"
        return "general"

    def _build_doc_prompt(self, task: AgentTask) -> str:
        parts = []
        if task.context:
            parts.append(f"## Existing Code/Context\n{task.context}")
        parts.append(f"## Documentation Request\n{task.description}")
        if task.language:
            parts.append(f"Language/Framework: {task.language}")
        parts.append("Generate complete, professional documentation.")
        return "\n\n".join(parts)
