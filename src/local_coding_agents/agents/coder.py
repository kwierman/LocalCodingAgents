"""
Coder Agent
===========
Specializes in writing, refactoring, and explaining code.
"""

import re
import time
from typing import Optional
from .base import BaseAgent, AgentRole, AgentTask, AgentResult
from ..models.loader import ModelLoader
from ..config.settings import Settings


class CoderAgent(BaseAgent):
    """
    The primary code generation agent.
    
    Capabilities:
      - Write new functions, classes, modules
      - Refactor existing code for clarity/performance
      - Explain code logic
      - Convert code between languages
      - Implement algorithms from descriptions
    """

    @property
    def role(self) -> AgentRole:
        return AgentRole.CODER

    @property
    def system_prompt(self) -> str:
        return """You are an expert software engineer and coding assistant.

Your responsibilities:
1. Write clean, efficient, well-documented code
2. Follow language-specific best practices and idioms
3. Add type hints (Python), proper error handling, and docstrings
4. Prefer simple, readable solutions over clever complexity
5. When writing code, ALWAYS wrap it in proper markdown code blocks

Code Quality Standards:
- Python: PEP 8, type hints, docstrings, f-strings
- JavaScript/TypeScript: ESM modules, async/await, JSDoc
- Follow SOLID principles
- Handle edge cases and errors explicitly

Output Format:
- Briefly explain your approach (2-3 sentences)
- Provide the complete, runnable code
- Add usage examples if appropriate
- Note any dependencies or requirements"""

    def run(self, task: AgentTask) -> AgentResult:
        self.log(f"Working on: {task.description[:60]}...")
        start = time.time()

        mode = self._detect_mode(task.description)
        prompt = self._build_prompt(task, mode)
        
        response = self._generate(prompt)
        code_blocks = self._extract_code_blocks(response)
        
        return AgentResult(
            agent_name=self.name,
            task_id=task.task_id,
            success=True,
            content=response,
            code_blocks=code_blocks,
            next_agent="reviewer" if code_blocks else None,
            elapsed_seconds=time.time() - start,
            metadata={"mode": mode, "language": task.language}
        )

    def _detect_mode(self, description: str) -> str:
        desc_lower = description.lower()
        if any(w in desc_lower for w in ["refactor", "improve", "optimize", "clean up"]):
            return "refactor"
        elif any(w in desc_lower for w in ["explain", "what does", "how does", "understand"]):
            return "explain"
        elif any(w in desc_lower for w in ["convert", "translate", "port"]):
            return "convert"
        return "write"

    def _build_prompt(self, task: AgentTask, mode: str) -> str:
        mode_instructions = {
            "write": "Write the complete implementation for the following requirement:",
            "refactor": "Refactor the following code, improving readability, performance, and maintainability:",
            "explain": "Explain the following code clearly, covering what it does, how it works, and any gotchas:",
            "convert": "Convert the following code to the target language, preserving logic and adding idiomatic patterns:",
        }
        instruction = mode_instructions.get(mode, mode_instructions["write"])
        
        parts = []
        if task.context:
            parts.append(f"## Codebase Context\n{task.context}")
        
        parts.append(f"## Instruction\n{instruction}")
        parts.append(f"## Request\n{task.description}")
        
        if task.language:
            parts.append(f"Target language: **{task.language}**")
        
        return "\n\n".join(parts)

    def _extract_code_blocks(self, text: str) -> list[str]:
        pattern = r"```(?:\w+)?\n(.*?)```"
        return re.findall(pattern, text, re.DOTALL)
