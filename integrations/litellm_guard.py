"""Drop-in BastionLab Guard callback for LiteLLM SDK & Proxy.

LiteLLM Proxy `litellm_config.yaml`:
    litellm_settings:
      callbacks: ["integrations.litellm_guard.proxy_handler_instance"]
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from bastionlab_guard import Guard, ToolPolicy

try:
    from litellm.integrations.custom_logger import CustomLogger as _BaseLogger
except Exception:  # pragma: no cover - allows standalone use without litellm installed
    class _BaseLogger:  # type: ignore[no-redef]
        pass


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
                res = self.guard.check_tool_call(name, args, tool_policy=self.tool_policy)
                if res.decision == "BLOCK":
                    raise ValueError(f"BastionLab Guard blocked tool call '{name}': {res.policy_id}")
        return response


proxy_handler_instance: Optional[BastionLiteLLMGuard] = None


def get_proxy_handler() -> BastionLiteLLMGuard:
    global proxy_handler_instance
    if proxy_handler_instance is None:
        proxy_handler_instance = BastionLiteLLMGuard()
    return proxy_handler_instance
