from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from pattern_aware_runtime import PatternAwareRuntime


@dataclass
class OpenClawAdapter:
    runtime: PatternAwareRuntime

    def on_assistant_event(self, session_id: str, event: Dict[str, Any]) -> None:
        metadata = event.get("metadata", {})
        tool_posterior = metadata.get("tool_posterior")
        if isinstance(tool_posterior, dict):
            self.runtime.on_thinking_step(
                session_id=session_id,
                tool_posterior={str(key): float(value) for key, value in tool_posterior.items()},
                metadata={"event_type": event.get("type", "assistant")},
            )

    def before_tool_call(self, session_id: str, tool_name: str, tool_args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.runtime.before_tool_call(
            session_id=session_id,
            tool_name=tool_name,
            args=tool_args or {},
        )

    def after_tool_call(
        self,
        session_id: str,
        tool_name: str,
        status: str,
        tool_args: Optional[Dict[str, Any]] = None,
        result_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.runtime.after_tool_call(
            session_id=session_id,
            tool_name=tool_name,
            status=status,
            args=tool_args or {},
            result_meta=result_meta or {},
        )

    def agent_end(self, session_id: str) -> None:
        self.runtime.end_session(session_id)
