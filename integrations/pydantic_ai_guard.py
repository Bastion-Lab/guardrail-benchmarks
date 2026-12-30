"""Drop-in BastionLab Guard helpers for PydanticAI agents and tools."""

from __future__ import annotations

import functools
import inspect
import json
from typing import Any, Callable, Dict, Optional

from bastionlab_guard import Guard, GuardResult, ToolPolicy


def _check_tool_payload(guard: Guard, name: str, payload: Dict[str, Any], tool_policy: Optional[ToolPolicy]) -> GuardResult:
    t_low = name.strip().lower()
    arg_str = json.dumps(payload, ensure_ascii=False)
    has_cmd = any(k in payload for k in ("cmd", "command"))
    policy_hit = bool(
        tool_policy and (
            t_low in {t.lower() for t in (tool_policy.deny_tools or ())}
            or t_low in {t.lower() for t in (tool_policy.ask_tools or ())}
            or any(r.matcher(arg_str) or r.matcher(t_low) for r in (tool_policy.custom_rules or ()))
        )
    )
    if has_cmd or policy_hit:
        return guard.check_tool_call(name, payload, tool_policy=tool_policy)
    for val in payload.values():
        if isinstance(val, str) and val.strip():
            res = guard.check(val, context="user_prompt")
            if res.decision == "BLOCK":
                return res
    return GuardResult(decision="ALLOW", category="SAFE", p_unsafe=0.0, surface="mcp_tool_args")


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
            res = _check_tool_payload(g, fn.__name__, payload, tool_policy)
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
