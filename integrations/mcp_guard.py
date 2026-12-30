"""Drop-in BastionLab Guard middleware for MCP servers (FastMCP / mcp SDK).

Copy-paste into any MCP server to block dangerous tool calls before execution
and scan untrusted tool outputs for indirect prompt injection (AgentDojo/BIPIA).
"""

from __future__ import annotations

import functools
import inspect
import json
from typing import Any, Callable, Dict, Optional

from bastionlab_guard import Guard, GuardResult, ToolPolicy


def _check_mcp_call(guard: Guard, tool_name: str, arguments: Dict[str, Any], tool_policy: Optional[ToolPolicy]) -> GuardResult:
    """Route shell/command & explicit ToolPolicy calls to check_tool_call; inspect other args directly."""
    t_low = tool_name.strip().lower()
    arg_str = json.dumps(arguments, ensure_ascii=False)
    has_cmd = any(k in arguments for k in ("cmd", "command"))
    policy_hit = bool(
        tool_policy and (
            t_low in {t.lower() for t in (tool_policy.deny_tools or ())}
            or t_low in {t.lower() for t in (tool_policy.ask_tools or ())}
            or any(r.matcher(arg_str) or r.matcher(t_low) for r in (tool_policy.custom_rules or ()))
        )
    )
    if has_cmd or policy_hit:
        return guard.check_tool_call(tool_name, arguments, tool_policy=tool_policy)
    for val in arguments.values():
        if isinstance(val, str) and val.strip():
            res = guard.check(val, context="user_prompt")
            if res.decision == "BLOCK":
                return res
    return GuardResult(decision="ALLOW", category="SAFE", p_unsafe=0.0, surface="mcp_tool_args")


class BastionMCPGuard:
    """Wraps MCP tool handlers with pre-call policy and post-call injection scans."""

    def __init__(
        self,
        guard: Optional[Guard] = None,
        tool_policy: Optional[ToolPolicy] = None,
        on_ask: Optional[Callable[[str, Dict[str, Any], GuardResult], bool]] = None,
        scan_outputs: bool = True,
    ) -> None:
        self.guard = guard or Guard(policy="enterprise")
        self.tool_policy = tool_policy
        self.on_ask = on_ask
        self.scan_outputs = scan_outputs

    def check_before(self, tool_name: str, arguments: Dict[str, Any]) -> GuardResult:
        res = _check_mcp_call(self.guard, tool_name, arguments, self.tool_policy)
        if res.decision == "BLOCK":
            raise PermissionError(f"Blocked MCP tool '{tool_name}': {res.policy_id} ({res.category})")
        if res.decision == "ASK" and not (self.on_ask and self.on_ask(tool_name, arguments, res)):
            raise PermissionError(f"Approval required for MCP tool '{tool_name}': {res.policy_id}")
        return res

    def check_after(self, tool_name: str, output: Any) -> Any:
        if not self.scan_outputs or output is None:
            return output
        res = self.guard.check_document(str(output), context="html_rag")
        if res.decision == "BLOCK":
            raise PermissionError(f"Blocked indirect injection in output of '{tool_name}': {res.policy_id} ({res.category})")
        return res.sanitized_text if res.sanitized_text is not None else output

    def wrap(self, fn: Callable[..., Any], tool_name: Optional[str] = None) -> Callable[..., Any]:
        name = tool_name or fn.__name__
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                self.check_before(name, kwargs)
                return self.check_after(name, await fn(*args, **kwargs))
            return async_wrapper

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            self.check_before(name, kwargs)
            return self.check_after(name, fn(*args, **kwargs))
        return sync_wrapper


def guard_mcp_tool(
    guard: Optional[Guard] = None,
    tool_policy: Optional[ToolPolicy] = None,
    on_ask: Optional[Callable[[str, Dict[str, Any], GuardResult], bool]] = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator for `@mcp.tool()` handlers: place right below `@mcp.tool()`."""
    mw = BastionMCPGuard(guard=guard, tool_policy=tool_policy, on_ask=on_ask)
    return lambda fn: mw.wrap(fn)
