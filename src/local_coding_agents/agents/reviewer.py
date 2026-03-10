"""
Reviewer Agent
==============
Reviews code for bugs, security, performance, and style.
"""

import re
import time
from .base import BaseAgent, AgentRole, AgentTask, AgentResult


class ReviewerAgent(BaseAgent):
    """
    Code review agent that catches bugs, security issues, and style problems.
    
    Outputs structured review with: summary, issues (severity-ranked), suggestions.
    """

    @property
    def role(self) -> AgentRole:
        return AgentRole.REVIEWER

    @property
    def system_prompt(self) -> str:
        return """You are a senior code reviewer with deep expertise in software quality, security, and performance.

Your review MUST cover:
1. **Bugs & Logic Errors**: Off-by-one errors, null/None handling, race conditions
2. **Security Issues**: Injection risks, hardcoded secrets, insecure defaults, input validation
3. **Performance**: Unnecessary loops, N+1 queries, memory leaks, blocking I/O
4. **Code Quality**: Readability, naming, complexity, code duplication (DRY)
5. **Error Handling**: Missing try/except, unhandled edge cases
6. **Type Safety**: Missing types, incorrect assumptions

Output Format (always use this structure):
## Review Summary
[Overall assessment in 1-2 sentences]

## Issues Found
### 🔴 Critical (must fix)
- [issue]: [location] - [explanation and fix]

### 🟡 Warning (should fix)
- [issue]: [location] - [explanation]

### 🔵 Suggestion (nice to have)
- [suggestion]: [reason]

## Revised Code
[If changes needed, provide the corrected version]

## Verdict
APPROVED | NEEDS_CHANGES | REJECTED"""

    def run(self, task: AgentTask) -> AgentResult:
        self.log(f"Reviewing code for task: {task.task_id}")
        start = time.time()

        prompt = self._build_review_prompt(task)
        response = self._generate(prompt)
        
        verdict = self._extract_verdict(response)
        issues = self._count_issues(response)
        revised_code = self._extract_code_blocks(response)

        # Suggest debugger if critical issues, otherwise done
        next_agent = "debugger" if issues["critical"] > 0 else None

        return AgentResult(
            agent_name=self.name,
            task_id=task.task_id,
            success=True,
            content=response,
            code_blocks=revised_code,
            next_agent=next_agent,
            elapsed_seconds=time.time() - start,
            metadata={
                "verdict": verdict,
                "issues": issues,
            }
        )

    def _build_review_prompt(self, task: AgentTask) -> str:
        parts = []
        if task.context:
            parts.append(f"## Project Context\n{task.context}")
        parts.append(f"## Code to Review\n{task.description}")
        if task.language:
            parts.append(f"Language: {task.language}")
        return "\n\n".join(parts)

    def _extract_verdict(self, text: str) -> str:
        for verdict in ["APPROVED", "NEEDS_CHANGES", "REJECTED"]:
            if verdict in text:
                return verdict
        return "NEEDS_CHANGES"

    def _count_issues(self, text: str) -> dict:
        return {
            "critical": len(re.findall(r"🔴", text)),
            "warnings": len(re.findall(r"🟡", text)),
            "suggestions": len(re.findall(r"🔵", text)),
        }

    def _extract_code_blocks(self, text: str) -> list[str]:
        return re.findall(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
