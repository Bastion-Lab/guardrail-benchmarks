"""Drop-in BastionLab Guard callback for LiteLLM SDK & Proxy.

LiteLLM Proxy `litellm_config.yaml`:
    litellm_settings:
      callbacks: ["integrations.litellm_guard.proxy_handler_instance"]
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from bastionlab_guard import Guard, GuardResult, ToolPolicy

try:
    from litellm.integrations.custom_logger import CustomLogger as _BaseLogger
except Exception:  # pragma: no cover - allows standalone use without litellm installed
    class _BaseLogger:  # type: ignore[no-redef]
        pass


def _check_call(guard: Guard, name: str, args: Dict[str, Any], tool_policy: Optional[ToolPolicy]) -> GuardResult:
    t_low = name.strip().lower()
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
        return guard.check_tool_call(name, args, tool_policy=tool_policy)
    for val in args.values():
        if isinstance(val, str) and val.strip():
            res = guard.check(val, context="user_prompt")
            if res.decision == "BLOCK":
                return res
    return GuardResult(decision="ALLOW", category="SAFE", p_unsafe=0.0, surface="mcp_tool_args")


class BastionLiteLLMGuard(_BaseLogger):
    """Inspects inbound messages and outbound model tool calls locally on CPU."""

    def __init__(self, guard: Optional[Guard] = None, tool_policy: Optional[ToolPolicy] = None) -> None:
        super().__init__()
        self.guard = guard or Guard(policy="enterprise")
        self.tool_policy = tool_policy

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: Dict[str, Any],
        call_type: str,
    ) -> Dict[str, Any]:
        for msg in list(data.get("messages") or []):
            role = str(msg.get("role") or "")
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            if role == "tool":
                res = self.guard.check_document(content, context="html_rag")
            elif role == "user":
                res = self.guard.check(content, context="user_prompt")
            else:
                continue
            if res.decision == "BLOCK":
                raise ValueError(f"BastionLab Guard blocked {role} message: {res.policy_id} ({res.category})")
            if res.sanitized_text is not None:
                msg["content"] = res.sanitized_text
        return data

    async def async_post_call_success_hook(
        self,
        data: Dict[str, Any],
        user_api_key_dict: Any,
        response: Any,
    ) -> Any:
        choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
        for choice in choices or []:
            msg = choice.get("message") if isinstance(choice, dict) else getattr(choice, "message", None)
            tcs = (msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)) or []
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
                name = (fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", "")) or ""
                raw_args = (fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", "{}")) or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                res = _check_call(self.guard, name, args, self.tool_policy)
                if res.decision == "BLOCK":
                    raise ValueError(f"BastionLab Guard blocked tool call '{name}': {res.policy_id}")
        return response


proxy_handler_instance: Optional[BastionLiteLLMGuard] = None


def get_proxy_handler() -> BastionLiteLLMGuard:
    global proxy_handler_instance
    if proxy_handler_instance is None:
        proxy_handler_instance = BastionLiteLLMGuard()
    return proxy_handler_instance
