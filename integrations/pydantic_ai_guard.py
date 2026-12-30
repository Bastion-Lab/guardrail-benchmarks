"""Drop-in BastionLab Guard helpers for PydanticAI agents and tools."""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Dict, Optional

from bastionlab_guard import Guard, GuardResult, ToolPolicy


def guard_prompt(guard: Guard, prompt: str, context: str = "user_prompt") -> str:
    """Validate (and optionally sanitize secrets from) a user prompt before `agent.run`."""
    res = guard.check(prompt, context=context)
    if res.decision == "BLOCK":
        raise PermissionError(f"Prompt blocked by BastionLab Guard: {res.policy_id} ({res.category})")
    return res.sanitized_text if res.sanitized_text is not None else prompt


def guarded_tool(
    guard: Optional[Guard] = None,
    tool_policy: Optional[ToolPolicy] = None,
    on_ask: Optional[Callable[[str, Dict[str, Any], GuardResult], bool]] = None,
    scan_output: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap a PydanticAI `@agent.tool` or `@agent.tool_plain` function."""
    g = guard or Guard(policy="enterprise")

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        sig = inspect.signature(fn)

        def _pre(args: tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            bound = sig.bind_partial(*args, **kwargs)
            payload = {k: v for k, v in bound.arguments.items() if k != "ctx"}
            res = g.check_tool_call(fn.__name__, payload, tool_policy=tool_policy)
            if res.decision == "BLOCK":
                raise PermissionError(f"Tool '{fn.__name__}' blocked: {res.policy_id}")
            if res.decision == "ASK" and not (on_ask and on_ask(fn.__name__, payload, res)):
                raise PermissionError(f"Tool '{fn.__name__}' requires approval: {res.policy_id}")

        def _post(out: Any) -> Any:
            if not scan_output or out is None:
                return out
            res = g.check_document(str(out), context="html_rag")
            if res.decision == "BLOCK":
                raise PermissionError(f"Indirect injection blocked in '{fn.__name__}' output: {res.policy_id}")
            return res.sanitized_text if res.sanitized_text is not None else out

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                _pre(args, kwargs)
                return _post(await fn(*args, **kwargs))
            return async_wrapper

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            _pre(args, kwargs)
            return _post(fn(*args, **kwargs))
        return sync_wrapper

    return decorator
