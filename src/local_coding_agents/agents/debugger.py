"""
Debugger Agent
==============
Analyzes errors, tracebacks, and proposes fixes.
"""

import re
import time
from .base import BaseAgent, AgentRole, AgentTask, AgentResult


class DebuggerAgent(BaseAgent):
    """
    Specialized in diagnosing errors and producing fixes.
    
    Give it a traceback + code and it will:
      - Identify root cause
      - Explain why the error occurs
      - Provide a concrete fix
      - Suggest preventive measures
    """

    @property
    def role(self) -> AgentRole:
        return AgentRole.DEBUGGER

    @property
    def system_prompt(self) -> str:
        return """You are an expert debugger and software diagnostician.

Your debugging process:
1. **Read the error**: Parse the traceback or error message precisely
2. **Locate root cause**: Find the exact line and reason for failure
3. **Trace execution**: Follow the call stack to understand context
4. **Form hypothesis**: Explain WHY this error occurs
5. **Provide fix**: Give the corrected code
6. **Prevent recurrence**: Suggest how to avoid this class of bug

Output Format:
## Error Analysis
**Error Type**: [exception type]
**Root Cause**: [concise explanation]
**Where**: [file/line if known]

## Why This Happens
[Clear explanation of the failure mechanism]

## Fix
```[language]
[corrected code]
```

## What Changed
[Bullet list of changes made]

## Prevention
[How to avoid this class of bug in the future]

Be precise. Do not guess. If unsure, say so and list possibilities."""

    def run(self, task: AgentTask) -> AgentResult:
        self.log(f"Debugging: {task.task_id}")
        start = time.time()

        prompt = self._build_debug_prompt(task)
        response = self._generate(prompt)
        code_blocks = re.findall(r"```(?:\w+)?\n(.*?)```", response, re.DOTALL)

        return AgentResult(
            agent_name=self.name,
            task_id=task.task_id,
            success=True,
            content=response,
            code_blocks=code_blocks,
            next_agent="reviewer" if code_blocks else None,
            elapsed_seconds=time.time() - start,
        )

    def _build_debug_prompt(self, task: AgentTask) -> str:
        parts = []
        if task.context:
            parts.append(f"## Related Code Context\n{task.context}")
        parts.append(
            f"## Error / Bug Report\n{task.description}\n\n"
            "Please analyze this error and provide a complete fix."
        )
        if task.language:
            parts.append(f"Language: {task.language}")
        return "\n\n".join(parts)
