from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import requests

from pattern_aware_runtime import PatternAwareRuntime, RuntimeConfig, load_runtime


BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: Dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    output: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Action:
    type: str
    tool_name: Optional[str] = None
    args: Dict[str, Any] = field(default_factory=dict)
    final_answer: Optional[str] = None


@dataclass(frozen=True)
class AgentStep:
    thought: str
    tool_posterior: Dict[str, float]
    action: Action


@dataclass
class AgentState:
    session_id: str
    user_task: str
    observations: List[Dict[str, Any]] = field(default_factory=list)
    step_idx: int = 0
    final_answer: Optional[str] = None

    def append_observation(
        self,
        tool_name: str,
        args: Dict[str, Any],
        result: ToolResult,
        promotion: Dict[str, Any],
    ) -> None:
        self.observations.append(
            normalize_observation(
                {
                    "tool_name": tool_name,
                    "args": args,
                    "ok": result.ok,
                    "output": result.output,
                    "metadata": result.metadata,
                    "promotion": promotion,
                }
            )
        )


class StepModel(Protocol):
    def next_step(self, state: AgentState, tools: Sequence[ToolSpec]) -> AgentStep:
        ...


ToolHandler = Callable[[Dict[str, Any]], ToolResult]


class ToolRegistry:
    def __init__(self) -> None:
        self.specs: Dict[str, ToolSpec] = {}
        self.handlers: Dict[str, ToolHandler] = {}

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        self.specs[spec.name] = spec
        self.handlers[spec.name] = handler

    def execute(self, tool_name: str, args: Dict[str, Any]) -> ToolResult:
        handler = self.handlers.get(tool_name)
        if handler is None:
            return ToolResult(ok=False, output=f"Unknown tool: {tool_name}")
        return handler(args)

    def tool_specs(self) -> List[ToolSpec]:
        return [self.specs[key] for key in sorted(self.specs)]


class MinimalActThinkingAgent:
    def __init__(
        self,
        model: StepModel,
        tools: ToolRegistry,
        runtime: PatternAwareRuntime,
        max_steps: int = 8,
    ) -> None:
        self.model = model
        self.tools = tools
        self.runtime = runtime
        self.max_steps = max_steps

    def run(self, task: str, session_id: Optional[str] = None) -> AgentState:
        state = AgentState(session_id=session_id or str(uuid.uuid4()), user_task=task)
        try:
            while state.step_idx < self.max_steps and state.final_answer is None:
                state.step_idx += 1
                step = self.model.next_step(state, self.tools.tool_specs())
                self._validate_step(step)

                self.runtime.on_thinking_step(
                    session_id=state.session_id,
                    tool_posterior=step.tool_posterior,
                    metadata={"step_idx": state.step_idx, "thought": step.thought, "task": state.user_task},
                )

                if step.action.type == "final_answer":
                    state.final_answer = step.action.final_answer or ""
                    break

                if step.action.type != "tool_call" or step.action.tool_name is None:
                    raise ValueError(f"Unsupported action type: {step.action.type}")

                promotion = self.runtime.before_tool_call(
                    session_id=state.session_id,
                    tool_name=step.action.tool_name,
                    args=step.action.args,
                )
                result = self.tools.execute(step.action.tool_name, step.action.args)
                status = "success" if result.ok else "error"
                self.runtime.after_tool_call(
                    session_id=state.session_id,
                    tool_name=step.action.tool_name,
                    status=status,
                    args=step.action.args,
                    result_meta=result.metadata,
                )
                state.append_observation(
                    tool_name=step.action.tool_name,
                    args=step.action.args,
                    result=result,
                    promotion=promotion,
                )

            if state.final_answer is None:
                state.final_answer = "Stopped without final answer."
            return state
        finally:
            self.runtime.end_session(state.session_id)

    @staticmethod
    def _validate_step(step: AgentStep) -> None:
        if step.action.type not in {"tool_call", "final_answer"}:
            raise ValueError(f"Invalid action type: {step.action.type}")
        if step.action.type == "tool_call" and not step.action.tool_name:
            raise ValueError("tool_call action requires tool_name")
        if step.action.type == "final_answer" and step.action.final_answer is None:
            raise ValueError("final_answer action requires final_answer text")


class KeywordPlanningModel:
    """
    Minimal runnable demo model.

    This is not an LLM adapter. It is a tiny deterministic planner so the
    loop can run end-to-end without external dependencies. Replace it with a
    real model adapter once you wire the framework to an LLM.
    """

    def next_step(self, state: AgentState, tools: Sequence[ToolSpec]) -> AgentStep:
        task = state.user_task.lower()
        observations = state.observations
        wants_docker_smoke = "docker smoke" in task or "smoke" in task
        wants_node_smoke = "node" in task or "javascript" in task or "js " in task
        wants_explicit_pytest = "pytest" in task
        wants_repo_checks = "test" in task and not wants_explicit_pytest

        if not observations:
            if wants_node_smoke:
                return AgentStep(
                    thought="We should warm the Node Docker tool, then run a tiny JavaScript check.",
                    tool_posterior={"run_node": 0.78, "run_python": 0.08, "list_files": 0.06},
                    action=Action(type="tool_call", tool_name="list_files", args={"path": "."}),
                )
            if wants_docker_smoke:
                return AgentStep(
                    thought="We should warm the Python Docker tool, then run a tiny smoke check.",
                    tool_posterior={"run_python": 0.76, "run_shell_in_docker": 0.14, "list_files": 0.08},
                    action=Action(type="tool_call", tool_name="list_files", args={"path": "."}),
                )
            if wants_repo_checks:
                return AgentStep(
                    thought="We should inspect the repository and prepare the Docker shell checker.",
                    tool_posterior={"run_shell_in_docker": 0.76, "run_pytest": 0.12, "list_files": 0.08},
                    action=Action(type="tool_call", tool_name="list_files", args={"path": "."}),
                )
            if wants_explicit_pytest:
                return AgentStep(
                    thought="We should inspect the repository before running tests.",
                    tool_posterior={"list_files": 0.72, "run_pytest": 0.21},
                    action=Action(type="tool_call", tool_name="list_files", args={"path": "."}),
                )
            if "find" in task or "search" in task:
                return AgentStep(
                    thought="We should search files first.",
                    tool_posterior={"grep_text": 0.74, "list_files": 0.18},
                    action=Action(type="tool_call", tool_name="grep_text", args={"pattern": task, "path": "."}),
                )
            return AgentStep(
                thought="We should inspect the workspace first.",
                tool_posterior={"list_files": 0.70, "read_file": 0.15},
                action=Action(type="tool_call", tool_name="list_files", args={"path": "."}),
            )

        last = normalize_observation(observations[-1])
        if last["tool_name"] == "list_files" and wants_node_smoke:
            node_code = "console.log('node-smoke-ok'); console.log(process.version); console.log(process.cwd())"
            return AgentStep(
                thought="The Node Docker tool should now be warm enough for the JavaScript smoke check.",
                tool_posterior={"run_node": 0.88, "run_python": 0.04},
                action=Action(type="tool_call", tool_name="run_node", args={"code": node_code}),
            )

        if last["tool_name"] == "list_files" and wants_docker_smoke:
            smoke_code = (
                "import os, sys; "
                "print('docker-smoke-ok'); "
                "print('cwd=' + os.getcwd()); "
                "print('python=' + sys.version.split()[0])"
            )
            return AgentStep(
                thought="The Docker Python tool should now be warm enough for the smoke check.",
                tool_posterior={"run_python": 0.88, "run_shell_in_docker": 0.06},
                action=Action(type="tool_call", tool_name="run_python", args={"code": smoke_code}),
            )

        if last["tool_name"] == "list_files" and wants_repo_checks:
            check_command = (
                "python -m py_compile "
                "minimal_act_loop.py "
                "pattern_aware_runtime.py "
                "speculative_tool_mvp.py "
                "generate_docker_traces.py"
            )
            return AgentStep(
                thought="Run focused checks for the Docker heavy-tool MVP instead of collecting the whole monorepo.",
                tool_posterior={"run_shell_in_docker": 0.86, "run_pytest": 0.05},
                action=Action(type="tool_call", tool_name="run_shell_in_docker", args={"command": check_command}),
            )

        if last["tool_name"] == "list_files" and wants_explicit_pytest:
            return AgentStep(
                thought="The user explicitly asked for pytest, so run pytest in Docker.",
                tool_posterior={"run_pytest": 0.78, "read_file": 0.12},
                action=Action(type="tool_call", tool_name="run_pytest", args={"path": "."}),
            )

        if last["tool_name"] == "grep_text":
            return AgentStep(
                thought="We have enough search output to answer.",
                tool_posterior={},
                action=Action(type="final_answer", final_answer=last["output"]),
            )

        if last["tool_name"] == "run_pytest":
            summary = "Tests passed." if last["ok"] else f"Tests failed.\n{last['output']}"
            return AgentStep(
                thought="We can now summarize the result.",
                tool_posterior={},
                action=Action(type="final_answer", final_answer=summary),
            )

        if last["tool_name"] in {"run_python", "run_shell_in_docker", "run_node"}:
            metadata = last["metadata"]
            warm = metadata.get("warmup", {})
            used_warm = metadata.get("used_prewarmed_container")
            if last["ok"]:
                summary = (
                    "Docker tool check passed.\n"
                    f"used_prewarmed_container={used_warm}\n"
                    f"container_status={warm.get('container_status')}\n"
                    f"duration_ms={metadata.get('duration_ms')}\n"
                    f"{last['output']}"
                ).strip()
            else:
                summary = (
                    "Docker tool check failed.\n"
                    f"used_prewarmed_container={used_warm}\n"
                    f"container_status={warm.get('container_status')}\n"
                    f"{last['output']}"
                ).strip()
            return AgentStep(
                thought="We can now summarize the Docker-backed tool result.",
                tool_posterior={},
                action=Action(type="final_answer", final_answer=summary),
            )

        rendered = render_observations(observations)
        return AgentStep(
            thought="We have enough information to answer.",
            tool_posterior={},
            action=Action(type="final_answer", final_answer=rendered),
        )


class OpenAIChatStepModel:
    """
    Real LLM step adapter using an OpenAI-compatible Chat Completions endpoint.

    Required environment variable:
    - OPENAI_API_KEY

    Optional:
    - OPENAI_BASE_URL, defaults to https://api.openai.com/v1
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 60.0,
        temperature: float = 0.2,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for the OpenAIChatStepModel.")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature

    def next_step(self, state: AgentState, tools: Sequence[ToolSpec]) -> AgentStep:
        payload = self._build_request_payload(state, tools)
        raw = self._post_json(f"{self.base_url}/chat/completions", payload)
        step_json = self._extract_json_content(raw)
        return parse_agent_step(step_json)

    def _build_request_payload(self, state: AgentState, tools: Sequence[ToolSpec]) -> Dict[str, Any]:
        system_prompt = build_step_system_prompt()
        prompt_observations = [build_prompt_observation(item) for item in state.observations[-6:]]
        user_payload = {
            "task": state.user_task,
            "step_idx": state.step_idx,
            "tools": [asdict(tool) for tool in tools],
            "observation_schema_version": 2,
            "observations": prompt_observations,
        }
        return {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=True)},
            ],
        }

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            response = requests.post(
                url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as exc:
            detail = exc.response.text if exc.response is not None else str(exc)
            raise RuntimeError(f"OpenAI API error: {detail}") from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"OpenAI API request failed: {exc}") from exc

    @staticmethod
    def _extract_json_content(response_payload: Dict[str, Any]) -> Dict[str, Any]:
        choices = response_payload.get("choices", [])
        if not choices:
            raise ValueError("LLM response contained no choices.")
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return json.loads(content)
        if isinstance(content, list):
            text_parts = [item.get("text", "") for item in content if item.get("type") in {"text", "output_text"}]
            joined = "".join(text_parts).strip()
            return json.loads(joined)
        raise ValueError("Unexpected message content format from LLM response.")


def render_observations(observations: Sequence[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for item in observations:
        normalized = normalize_observation(item)
        lines.append(f"tool={normalized['tool_name']} ok={normalized['ok']}")
        lines.append(normalized["output"])
    return "\n".join(lines)


def build_step_system_prompt() -> str:
    return (
        "You are the step planner for a tool-using coding agent.\n"
        "Return exactly one JSON object with keys: thought, tool_posterior, action.\n"
        "tool_posterior must be an object mapping tool names to probabilities between 0 and 1.\n"
        "action must be an object with keys: type, tool_name, args, final_answer.\n"
        "Valid action.type values are tool_call and final_answer.\n"
        "If action.type is tool_call, provide tool_name and args.\n"
        "If action.type is final_answer, provide final_answer.\n"
        "Use only tools listed by the user payload.\n"
        "The user payload observations are structured. Prefer observations[*].result and status.\n"
        "observations[*].raw_output and observations[*].output are retained only for backward compatibility.\n"
        "Make the step locally optimal for completing the task.\n"
        "Return valid JSON only."
    )


def build_prompt_observation(item: Dict[str, Any]) -> Dict[str, Any]:
    normalized = normalize_observation(item)
    structured = dict(normalized["structured_observation"])
    return {
        "tool_name": normalized["tool_name"],
        "args": normalized["args"],
        "status": structured.get("status", "success" if normalized["ok"] else "error"),
        "result": structured,
        "raw_output": normalized["output"],
        "metadata": normalized["metadata"],
        "promotion": normalized["promotion"],
        "ok": normalized["ok"],
        "output": normalized["output"],
    }


def normalize_observation(item: Dict[str, Any]) -> Dict[str, Any]:
    tool_name = str(item.get("tool_name", "")).strip()
    args = item.get("args", {})
    metadata = item.get("metadata", {})
    promotion = item.get("promotion", {})
    ok = bool(item.get("ok", False))
    output = str(item.get("output", ""))
    if not isinstance(args, dict):
        args = {}
    if not isinstance(metadata, dict):
        metadata = {}
    if not isinstance(promotion, dict):
        promotion = {}

    structured = item.get("structured_observation")
    if not isinstance(structured, dict):
        structured = build_structured_observation(
            tool_name=tool_name,
            args=args,
            ok=ok,
            output=output,
            metadata=metadata,
        )

    return {
        "tool_name": tool_name,
        "args": dict(args),
        "ok": ok,
        "output": output,
        "metadata": dict(metadata),
        "promotion": dict(promotion),
        "structured_observation": structured,
    }


def build_structured_observation(
    tool_name: str,
    args: Dict[str, Any],
    ok: bool,
    output: str,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    status = "success" if ok else "error"
    common = {
        "tool_name": tool_name,
        "status": status,
        "args": dict(args),
        "metadata": dict(metadata),
    }

    if tool_name == "list_files":
        entries = [line.strip() for line in output.splitlines() if line.strip()]
        return {
            **common,
            "kind": "directory_listing",
            "path": str(metadata.get("path", args.get("path", "."))),
            "entries": entries,
            "entry_count": len(entries),
        }

    if tool_name == "read_file":
        lines = output.splitlines()
        return {
            **common,
            "kind": "file_read",
            "path": str(metadata.get("path", args.get("path", "."))),
            "content_preview": output,
            "line_count": len(lines),
            "char_count": len(output),
        }

    if tool_name == "grep_text":
        matches: List[Dict[str, Any]] = []
        unmatched_lines: List[str] = []
        for line in output.splitlines():
            parsed = _parse_rg_match_line(line)
            if parsed is None:
                if line.strip():
                    unmatched_lines.append(line)
                continue
            matches.append(parsed)
        return {
            **common,
            "kind": "text_search",
            "path": str(metadata.get("path", args.get("path", "."))),
            "pattern": str(metadata.get("pattern", args.get("pattern", ""))),
            "matches": matches,
            "match_count": len(matches),
            "unmatched_lines": unmatched_lines,
        }

    if tool_name == "run_pytest":
        return {
            **common,
            "kind": "pytest_run",
            "path": str(metadata.get("path", args.get("path", "."))),
            "returncode": metadata.get("returncode"),
            "duration_ms": metadata.get("duration_ms"),
            "summary_lines": _extract_pytest_summary_lines(output),
            "failure_headers": _extract_pytest_failure_headers(output),
            "output_preview": output[:4000],
        }

    if tool_name == "run_python":
        return {
            **common,
            "kind": "python_run",
            "returncode": metadata.get("returncode"),
            "duration_ms": metadata.get("duration_ms"),
            "used_prewarmed_container": metadata.get("used_prewarmed_container"),
            "output_preview": output[:4000],
        }

    if tool_name == "run_shell_in_docker":
        return {
            **common,
            "kind": "docker_shell_run",
            "returncode": metadata.get("returncode"),
            "duration_ms": metadata.get("duration_ms"),
            "used_prewarmed_container": metadata.get("used_prewarmed_container"),
            "output_preview": output[:4000],
        }

    if tool_name == "run_node":
        return {
            **common,
            "kind": "node_run",
            "returncode": metadata.get("returncode"),
            "duration_ms": metadata.get("duration_ms"),
            "used_prewarmed_container": metadata.get("used_prewarmed_container"),
            "output_preview": output[:4000],
        }

    return {
        **common,
        "kind": "raw_output",
        "output_preview": output[:4000],
    }


def _parse_rg_match_line(line: str) -> Optional[Dict[str, Any]]:
    match = re.match(r"^(.*?):(\d+):(.*)$", line)
    if match is None:
        return None
    return {
        "path": match.group(1),
        "line": int(match.group(2)),
        "text": match.group(3),
    }


def _extract_pytest_summary_lines(output: str) -> List[str]:
    return [
        line.strip()
        for line in output.splitlines()
        if line.strip().startswith("=") and " in " in line
    ]


def _extract_pytest_failure_headers(output: str) -> List[str]:
    return [
        line.strip()
        for line in output.splitlines()
        if line.startswith("FAILED ") or line.startswith("ERROR ")
    ]


def parse_agent_step(payload: Dict[str, Any]) -> AgentStep:
    thought = str(payload.get("thought", "")).strip()
    tool_posterior_raw = payload.get("tool_posterior") or {}
    action_raw = payload.get("action") or {}

    if not isinstance(tool_posterior_raw, dict):
        raise ValueError("tool_posterior must be an object.")
    tool_posterior = {}
    for key, value in tool_posterior_raw.items():
        try:
            probability = float(value)
        except (TypeError, ValueError):
            continue
        if probability > 0:
            tool_posterior[str(key)] = probability

    if not isinstance(action_raw, dict):
        raise ValueError("action must be an object.")
    args_raw = action_raw.get("args") or {}
    if not isinstance(args_raw, dict):
        raise ValueError("action.args must be an object or null.")

    action = Action(
        type=str(action_raw.get("type", "")).strip(),
        tool_name=None if action_raw.get("tool_name") is None else str(action_raw.get("tool_name")),
        args=dict(args_raw),
        final_answer=None if action_raw.get("final_answer") is None else str(action_raw.get("final_answer")),
    )
    return AgentStep(thought=thought, tool_posterior=tool_posterior, action=action)


class DockerToolRunner:
    def __init__(self, runtime: PatternAwareRuntime, workspace_root: Path) -> None:
        self.runtime = runtime
        self.workspace_root = workspace_root

    def _run_in_python_container(
        self,
        *,
        tool_name: str,
        container_command: str,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        image_alias = self.runtime.store.image_for_tool(tool_name)
        if image_alias is None:
            return ToolResult(ok=False, output=f"No image mapping configured for {tool_name}.")
        image_spec = self.runtime.store.images.get(image_alias)
        if image_spec is None:
            return ToolResult(ok=False, output=f"Unknown image alias: {image_alias}")

        warm = self.runtime.acquire_warm_container(tool_name, wait_seconds=0.0)
        used_prewarmed_container = bool(warm.get("container_ready") and warm.get("container_name"))
        if used_prewarmed_container:
            command = [
                "docker",
                "exec",
                "-w",
                "/workspace",
                str(warm["container_name"]),
                "sh",
                "-lc",
                container_command,
            ]
        else:
            command = [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{self.workspace_root}:/workspace",
                "-w",
                "/workspace",
                image_spec.image,
                "sh",
                "-lc",
                container_command,
            ]
        env = dict(os.environ)
        env.pop("DOCKER_HOST", None)
        try:
            started_at = time.time()
            completed = subprocess.run(command, text=True, capture_output=True, check=False, env=env)
        except FileNotFoundError:
            return ToolResult(ok=False, output="docker is not installed or not in PATH.")

        duration_ms = int((time.time() - started_at) * 1000.0)
        output = (completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else "")
        metadata = {
            "returncode": completed.returncode,
            "duration_ms": duration_ms,
            "image_alias": image_alias,
            "image": image_spec.image,
            "ran_in_docker": True,
            "used_prewarmed_container": used_prewarmed_container,
            "warmup": warm,
        }
        metadata.update(extra_metadata or {})
        return ToolResult(
            ok=completed.returncode == 0,
            output=output[:16000],
            metadata=metadata,
        )

    def run_pytest(self, args: Dict[str, Any]) -> ToolResult:
        tool_name = "run_pytest"
        target_path = str(args.get("path", ".")).strip() or "."
        container_command = (
            "python -m pip show pytest >/dev/null 2>&1 "
            "|| python -m pip install -q pytest >/tmp/pip-install.log 2>&1; "
            f"python -m pytest {shell_quote(target_path)}"
        )
        return self._run_in_python_container(
            tool_name=tool_name,
            container_command=container_command,
            extra_metadata={"path": target_path},
        )

    def run_python(self, args: Dict[str, Any]) -> ToolResult:
        code = str(args.get("code", "")).strip()
        if not code:
            return ToolResult(ok=False, output="run_python requires a non-empty code argument.")
        return self._run_in_python_container(
            tool_name="run_python",
            container_command=f"python -c {shell_quote(code)}",
            extra_metadata={"code_preview": code[:1000]},
        )

    def run_shell_in_docker(self, args: Dict[str, Any]) -> ToolResult:
        command = str(args.get("command", "")).strip()
        if not command:
            return ToolResult(ok=False, output="run_shell_in_docker requires a non-empty command argument.")
        return self._run_in_python_container(
            tool_name="run_shell_in_docker",
            container_command=command,
            extra_metadata={"command": command},
        )

    def run_node(self, args: Dict[str, Any]) -> ToolResult:
        code = str(args.get("code", "")).strip()
        if not code:
            return ToolResult(ok=False, output="run_node requires a non-empty code argument.")
        return self._run_in_python_container(
            tool_name="run_node",
            container_command=f"node -e {shell_quote(code)}",
            extra_metadata={"code_preview": code[:1000]},
        )


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def make_default_tools(runtime: PatternAwareRuntime, workspace_root: Path) -> ToolRegistry:
    registry = ToolRegistry()
    docker_tools = DockerToolRunner(runtime=runtime, workspace_root=workspace_root)

    registry.register(
        ToolSpec(
            name="list_files",
            description="List files under a path.",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
        handle_list_files,
    )
    registry.register(
        ToolSpec(
            name="read_file",
            description="Read a local file.",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
        handle_read_file,
    )
    registry.register(
        ToolSpec(
            name="grep_text",
            description="Search text recursively with ripgrep.",
            input_schema={
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
            },
        ),
        handle_grep_text,
    )
    registry.register(
        ToolSpec(
            name="run_pytest",
            description="Run pytest in Docker for a directory.",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
        docker_tools.run_pytest,
    )
    registry.register(
        ToolSpec(
            name="run_python",
            description="Run a Python snippet in the Docker-backed Python environment.",
            input_schema={"type": "object", "properties": {"code": {"type": "string"}}},
        ),
        docker_tools.run_python,
    )
    registry.register(
        ToolSpec(
            name="run_shell_in_docker",
            description="Run a shell command in the Docker-backed Python environment.",
            input_schema={"type": "object", "properties": {"command": {"type": "string"}}},
        ),
        docker_tools.run_shell_in_docker,
    )
    registry.register(
        ToolSpec(
            name="run_node",
            description="Run a JavaScript snippet in the Docker-backed Node environment.",
            input_schema={"type": "object", "properties": {"code": {"type": "string"}}},
        ),
        docker_tools.run_node,
    )
    return registry


def _resolve_workspace_path(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def handle_list_files(args: Dict[str, Any]) -> ToolResult:
    path = _resolve_workspace_path(str(args.get("path", ".")))
    if not path.exists():
        return ToolResult(ok=False, output=f"Path does not exist: {path}")
    entries = sorted(item.name for item in path.iterdir())
    return ToolResult(ok=True, output="\n".join(entries[:200]), metadata={"path": str(path)})


def handle_read_file(args: Dict[str, Any]) -> ToolResult:
    path = _resolve_workspace_path(str(args.get("path", ".")))
    if not path.exists():
        return ToolResult(ok=False, output=f"File does not exist: {path}")
    if path.is_dir():
        return ToolResult(ok=False, output=f"Expected file but got directory: {path}")
    content = path.read_text(encoding="utf-8", errors="replace")
    return ToolResult(ok=True, output=content[:8000], metadata={"path": str(path)})


def handle_grep_text(args: Dict[str, Any]) -> ToolResult:
    pattern = str(args.get("pattern", "")).strip()
    if not pattern:
        return ToolResult(ok=False, output="Missing search pattern.")
    path = _resolve_workspace_path(str(args.get("path", ".")))
    command = ["rg", "-n", pattern, str(path)]
    try:
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
    except FileNotFoundError:
        return ToolResult(ok=False, output="rg is not installed.")
    ok = completed.returncode in {0, 1}
    output = completed.stdout if completed.stdout else completed.stderr
    return ToolResult(ok=ok, output=output[:8000], metadata={"path": str(path), "pattern": pattern})


def build_runtime(config_path: Path, trace_path: Optional[Path]) -> PatternAwareRuntime:
    return load_runtime(
        config_path=config_path,
        trace_path=trace_path,
        runtime_overrides=RuntimeConfig(
            min_pattern_score=0.70,
            min_tool_probability=0.60,
            max_candidates=1,
            wait_for_pull_seconds=0.8,
            warmup_level="container",
            pull_ttl_seconds=600.0,
            max_parallel_pulls=2,
        ),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal ACT/THINKING loop with pattern-aware Docker prewarm.")
    parser.add_argument("--task", required=True, help="User task for the agent.")
    parser.add_argument(
        "--runtime-config",
        type=Path,
        default=BASE_DIR / "example_runtime_config.json",
        help="Path to runtime config JSON.",
    )
    parser.add_argument(
        "--trace-path",
        type=Path,
        default=BASE_DIR / "runtime_trace.jsonl",
        help="Path to runtime trace JSONL output.",
    )
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--session-id", default=None)
    parser.add_argument(
        "--model-backend",
        choices=["keyword", "openai_chat", "deepseek_chat"],
        default="keyword",
        help="Planner backend. deepseek_chat uses the DeepSeek OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--llm-model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),
        help="Model name for the openai_chat backend.",
    )
    parser.add_argument(
        "--llm-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="Base URL for the OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the final agent state as JSON.",
    )
    return parser


def build_model(args: argparse.Namespace) -> StepModel:
    if args.model_backend == "keyword":
        return KeywordPlanningModel()
    if args.model_backend == "deepseek_chat":
        return OpenAIChatStepModel(
            model=args.llm_model if args.llm_model != os.environ.get("OPENAI_MODEL", "gpt-4.1-mini") else "deepseek-chat",
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            api_key=os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        )
    return OpenAIChatStepModel(
        model=args.llm_model,
        base_url=args.llm_base_url,
        api_key=os.environ.get("OPENAI_API_KEY"),
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    runtime = build_runtime(args.runtime_config, args.trace_path)
    workspace_root = Path.cwd().resolve()
    runtime.configure_workspace(workspace_root)
    agent = MinimalActThinkingAgent(
        model=build_model(args),
        tools=make_default_tools(runtime=runtime, workspace_root=workspace_root),
        runtime=runtime,
        max_steps=args.max_steps,
    )
    try:
        state = agent.run(task=args.task, session_id=args.session_id)
    finally:
        runtime.shutdown()

    if args.json:
        print(json.dumps(asdict(state), ensure_ascii=True, indent=2))
        return

    print(f"session_id={state.session_id}")
    print(f"steps={state.step_idx}")
    print("final_answer:")
    print(state.final_answer or "")


if __name__ == "__main__":
    main()
