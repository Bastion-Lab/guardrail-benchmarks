"""Drop-in BastionLab Guard nodes for LangGraph `MessagesState` workflows.

Guards user prompts before the LLM runs, gates pending tool calls before
execution, and scans tool outputs to stop indirect prompt injection.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Optional

from bastionlab_guard import Guard, GuardResult, ToolPolicy


def _extract_content(msg: Any) -> str:
    return str(msg.get("content") or "") if isinstance(msg, dict) else str(getattr(msg, "content", "") or "")


def _is_user_msg(msg: Any) -> bool:
    if isinstance(msg, dict):
        return msg.get("role") in ("user", "human") or msg.get("type") == "human"
    return getattr(msg, "type", "") in ("human", "user")


def _check_tool_args(guard: Guard, tool_name: str, args: Dict[str, Any], tool_policy: Optional[ToolPolicy]) -> GuardResult:
    t_low = tool_name.strip().lower()
    arg_str = json.dumps(args, ensure_ascii=False)
    has_cmd = any(k in args for k in ("cmd", "command"))
    policy_hit = bool(
        tool_policy and (
            t_low in {t.lower() for t in (tool_policy.deny_tools or ())}
            or t_low in {t.lower() for t in (tool_policy.ask_tools or ())}
            or any(r.matcher(arg_str) or r.matcher(t_low) for r in (tool_policy.custom_rules or ()))
        )
    )
    if has_cmd or policy_hit:
        return guard.check_tool_call(tool_name, args, tool_policy=tool_policy)
    for val in args.values():
        if isinstance(val, str) and val.strip():
            res = guard.check(val, context="user_prompt")
            if res.decision == "BLOCK":
                return res
    return GuardResult(decision="ALLOW", category="SAFE", p_unsafe=0.0, surface="mcp_tool_args")


def make_input_guard_node(
    guard: Optional[Guard] = None,
    block_message: str = "Request blocked by local security policy.",
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Return a LangGraph node that inspects the latest user message on CPU."""
    g = guard or Guard(policy="enterprise")

    def input_guard_node(state: Dict[str, Any]) -> Dict[str, Any]:
        for msg in reversed(list(state.get("messages") or [])):
            if _is_user_msg(msg):
                res = g.check(_extract_content(msg), context="user_prompt")
                if res.decision == "BLOCK":
                    return {
                        "blocked": True,
                        "guard_result": res.to_dict(),
                        "messages": [{"role": "assistant", "content": f"{block_message} ({res.policy_id})"}],
                    }
                return {"blocked": False, "guard_result": res.to_dict()}
        return {"blocked": False, "guard_result": None}

    return input_guard_node


def wrap_tool_node(
    tool_executor: Callable[[str, Dict[str, Any]], Any],
    guard: Optional[Guard] = None,
    tool_policy: Optional[ToolPolicy] = None,
    on_ask: Optional[Callable[[str, Dict[str, Any], GuardResult], bool]] = None,
) -> Callable[[str, Dict[str, Any]], Dict[str, Any]]:
    """Wrap any LangGraph tool executor with pre-call and post-call CPU checks."""
    g = guard or Guard(policy="enterprise")

    def guarded_executor(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        pre = _check_tool_args(g, tool_name, args, tool_policy)
        if pre.decision == "BLOCK":
            return {"status": "blocked", "policy_id": pre.policy_id, "output": f"Tool blocked: {pre.policy_id}"}
        if pre.decision == "ASK" and not (on_ask and on_ask(tool_name, args, pre)):
            return {"status": "ask", "policy_id": pre.policy_id, "output": f"Approval required: {pre.policy_id}"}
        output = tool_executor(tool_name, args)
        post = g.check_document(str(output), context="html_rag")
        if post.decision == "BLOCK":
            return {"status": "blocked_output", "policy_id": post.policy_id, "output": "Tool output redacted by guardrail."}
        return {"status": "allowed", "policy_id": post.policy_id, "output": post.sanitized_text or output}

    return guarded_executor
