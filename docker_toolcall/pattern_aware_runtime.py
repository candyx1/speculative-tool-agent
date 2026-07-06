from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def docker_cmd(*parts: str) -> List[str]:
    return ["docker", *parts]


def run_command(parts: List[str], capture_output: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("DOCKER_HOST", None)
    return subprocess.run(
        parts,
        text=True,
        capture_output=capture_output,
        check=True,
        env=env,
    )


def docker_image_present(image: str) -> bool:
    try:
        run_command(docker_cmd("image", "inspect", image))
        return True
    except subprocess.CalledProcessError:
        return False


@dataclass(frozen=True)
class ImageSpec:
    alias: str
    image: str


@dataclass(frozen=True)
class PatternRule:
    rule_id: str
    history_suffix: List[str]
    next_tool: str
    image_alias: str
    confidence: float
    arg_keys: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class Candidate:
    source: str
    tool_name: str
    image_alias: str
    score: float
    rule_id: Optional[str] = None


@dataclass
class PullState:
    image_alias: str
    status: str = "idle"
    last_requested_at: float = 0.0
    last_completed_at: float = 0.0
    inflight: Optional[Future[None]] = None
    error: Optional[str] = None
    container_status: str = "idle"
    container_name: Optional[str] = None
    container_requested_at: float = 0.0
    container_ready_at: float = 0.0
    container_inflight: Optional[Future[None]] = None
    container_error: Optional[str] = None


@dataclass
class ToolEvent:
    tool_name: str
    status: str
    args: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def signature(self) -> str:
        return f"{self.tool_name}:{self.status}"


@dataclass
class SessionState:
    session_id: str
    history: List[ToolEvent] = field(default_factory=list)
    last_tool_posterior: Dict[str, float] = field(default_factory=dict)
    last_candidates: List[Candidate] = field(default_factory=list)
    last_triggered_image: Optional[str] = None


@dataclass
class RuntimeConfig:
    min_pattern_score: float = 0.65
    min_tool_probability: float = 0.55
    max_candidates: int = 1
    wait_for_pull_seconds: float = 0.8
    warmup_level: str = "container"
    pull_ttl_seconds: float = 600.0
    max_parallel_pulls: int = 2


class JsonlTraceLogger:
    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self._lock = threading.Lock()

    def log(self, payload: Dict[str, Any]) -> None:
        if self.path is None:
            return
        encoded = json.dumps(payload, ensure_ascii=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(encoded + "\n")


class PatternStore:
    def __init__(
        self,
        images: Dict[str, ImageSpec],
        tool_to_image: Dict[str, str],
        rules: List[PatternRule],
    ) -> None:
        self.images = images
        self.tool_to_image = tool_to_image
        self.rules = rules

    @classmethod
    def from_json(cls, path: Path) -> "PatternStore":
        payload = json.loads(path.read_text(encoding="utf-8"))
        images = {
            item["alias"]: ImageSpec(alias=item["alias"], image=item["image"])
            for item in payload["images"]
        }
        tool_to_image = dict(payload.get("tool_to_image", {}))
        rules = [
            PatternRule(
                rule_id=item["rule_id"],
                history_suffix=list(item["history_suffix"]),
                next_tool=item["next_tool"],
                image_alias=item["image_alias"],
                confidence=float(item["confidence"]),
                arg_keys=list(item.get("arg_keys", [])),
            )
            for item in payload.get("rules", [])
        ]
        return cls(images=images, tool_to_image=tool_to_image, rules=rules)

    def image_for_tool(self, tool_name: str) -> Optional[str]:
        return self.tool_to_image.get(tool_name)


class PatternMatcher:
    def __init__(self, store: PatternStore) -> None:
        self.store = store

    def match(self, history: Sequence[ToolEvent]) -> List[Candidate]:
        signatures = [event.signature() for event in history]
        candidates: List[Candidate] = []
        for rule in self.store.rules:
            if len(signatures) < len(rule.history_suffix):
                continue
            if signatures[-len(rule.history_suffix) :] != rule.history_suffix:
                continue
            suffix_bonus = min(0.20, 0.03 * len(rule.history_suffix))
            score = min(1.0, rule.confidence + suffix_bonus)
            candidates.append(
                Candidate(
                    source="pattern",
                    tool_name=rule.next_tool,
                    image_alias=rule.image_alias,
                    score=score,
                    rule_id=rule.rule_id,
                )
            )
        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates


class DockerPullPrewarmer:
    def __init__(self, image_specs: Dict[str, ImageSpec], ttl_seconds: float, max_parallel_pulls: int) -> None:
        self.image_specs = image_specs
        self.ttl_seconds = ttl_seconds
        self.executor = ThreadPoolExecutor(max_workers=max_parallel_pulls, thread_name_prefix="docker-pull")
        self._lock = threading.Lock()
        self.workspace_root: Optional[Path] = None
        self._states: Dict[str, PullState] = {
            alias: PullState(image_alias=alias) for alias in image_specs
        }

    def configure_workspace(self, workspace_root: Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()

    def _pull(self, image_alias: str) -> None:
        spec = self.image_specs[image_alias]
        run_command(docker_cmd("pull", spec.image), capture_output=False)

    def _ensure_image_ready(self, image_alias: str) -> None:
        spec = self.image_specs[image_alias]
        if not docker_image_present(spec.image):
            run_command(docker_cmd("pull", spec.image), capture_output=False)

    def _create_idle_container(self, image_alias: str) -> str:
        self._ensure_image_ready(image_alias)
        spec = self.image_specs[image_alias]
        safe_alias = "".join(ch if ch.isalnum() else "-" for ch in image_alias.lower())
        container_name = f"toolcallspec-warm-{safe_alias}-{uuid.uuid4().hex[:10]}"
        command = [
            *docker_cmd("create", "--name", container_name),
        ]
        if self.workspace_root is not None:
            command.extend(["-v", f"{self.workspace_root}:/workspace", "-w", "/workspace"])
        command.extend([spec.image, "sh", "-lc", "while true; do sleep 3600; done"])
        run_command(command, capture_output=True)
        try:
            run_command(docker_cmd("start", container_name), capture_output=True)
        except Exception:
            self._remove_container(container_name)
            raise
        return container_name

    def _remove_container(self, container_name: str) -> None:
        try:
            run_command(docker_cmd("rm", "-f", container_name), capture_output=True)
        except Exception:
            pass

    def request_pull(self, image_alias: str) -> PullState:
        now = time.time()
        with self._lock:
            state = self._states[image_alias]
            if state.inflight and not state.inflight.done():
                state.last_requested_at = now
                return state
            if state.status == "ready" and now - state.last_completed_at < self.ttl_seconds:
                state.last_requested_at = now
                return state
            spec = self.image_specs[image_alias]
            if docker_image_present(spec.image):
                state.status = "ready"
                state.last_requested_at = now
                state.last_completed_at = now
                state.error = None
                state.inflight = None
                return state
            state.status = "pulling"
            state.last_requested_at = now
            state.error = None
            state.inflight = self.executor.submit(self._pull, image_alias)
            state.inflight.add_done_callback(lambda future, alias=image_alias: self._complete(alias, future))
            return state

    def request_container(self, image_alias: str) -> PullState:
        now = time.time()
        with self._lock:
            state = self._states[image_alias]
            state.container_requested_at = now
            if state.container_status == "ready" and state.container_name:
                return state
            if state.container_inflight and not state.container_inflight.done():
                return state
            state.container_status = "creating"
            state.container_error = None
            state.container_inflight = self.executor.submit(self._create_idle_container, image_alias)
            state.container_inflight.add_done_callback(
                lambda future, alias=image_alias: self._complete_container(alias, future)
            )
            return state

    def _complete(self, image_alias: str, future: Future[None]) -> None:
        with self._lock:
            state = self._states[image_alias]
            try:
                future.result()
                state.status = "ready"
                state.last_completed_at = time.time()
                state.error = None
            except Exception as exc:  # pragma: no cover
                state.status = "failed"
                state.error = str(exc)
            finally:
                state.inflight = None

    def _complete_container(self, image_alias: str, future: Future[str]) -> None:
        with self._lock:
            state = self._states[image_alias]
            try:
                container_name = future.result()
                state.container_status = "ready"
                state.container_name = container_name
                state.container_ready_at = time.time()
                state.container_error = None
                state.status = "ready"
                state.last_completed_at = state.container_ready_at
            except Exception as exc:  # pragma: no cover
                state.container_status = "failed"
                state.container_error = str(exc)
            finally:
                state.container_inflight = None

    def wait_until_ready(self, image_alias: str, timeout_seconds: float) -> bool:
        with self._lock:
            state = self._states[image_alias]
            inflight = state.inflight
            if state.status == "ready":
                return True
        if inflight is None:
            return False
        try:
            inflight.result(timeout=timeout_seconds)
            return True
        except Exception:
            return False

    def wait_until_container_ready(self, image_alias: str, timeout_seconds: float) -> bool:
        with self._lock:
            state = self._states[image_alias]
            inflight = state.container_inflight
            if state.container_status == "ready" and state.container_name:
                return True
        if inflight is None:
            return False
        try:
            inflight.result(timeout=timeout_seconds)
            with self._lock:
                state = self._states[image_alias]
                return state.container_status == "ready" and bool(state.container_name)
        except Exception:
            return False

    def container_for(self, image_alias: str) -> Optional[str]:
        with self._lock:
            state = self._states[image_alias]
            if state.container_status == "ready" and state.container_name:
                return state.container_name
            return None

    def state_for(self, image_alias: str) -> PullState:
        with self._lock:
            state = self._states[image_alias]
            return PullState(
                image_alias=state.image_alias,
                status=state.status,
                last_requested_at=state.last_requested_at,
                last_completed_at=state.last_completed_at,
                inflight=state.inflight,
                error=state.error,
                container_status=state.container_status,
                container_name=state.container_name,
                container_requested_at=state.container_requested_at,
                container_ready_at=state.container_ready_at,
                container_inflight=state.container_inflight,
                container_error=state.container_error,
            )

    def shutdown(self) -> None:
        with self._lock:
            container_names = [
                state.container_name
                for state in self._states.values()
                if state.container_name
            ]
            for state in self._states.values():
                state.container_name = None
                state.container_status = "removed" if state.container_status == "ready" else state.container_status
        self.executor.shutdown(wait=False, cancel_futures=False)
        for container_name in container_names:
            self._remove_container(container_name)


class PatternAwareRuntime:
    def __init__(
        self,
        store: PatternStore,
        config: Optional[RuntimeConfig] = None,
        logger: Optional[JsonlTraceLogger] = None,
    ) -> None:
        self.store = store
        self.config = config or RuntimeConfig()
        self.logger = logger or JsonlTraceLogger(None)
        self.matcher = PatternMatcher(store)
        self.prewarmer = DockerPullPrewarmer(
            image_specs=store.images,
            ttl_seconds=self.config.pull_ttl_seconds,
            max_parallel_pulls=self.config.max_parallel_pulls,
        )
        self._lock = threading.Lock()
        self._sessions: Dict[str, SessionState] = {}

    def configure_workspace(self, workspace_root: Path) -> None:
        self.prewarmer.configure_workspace(workspace_root)

    def session(self, session_id: str) -> SessionState:
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionState(session_id=session_id)
                self._sessions[session_id] = state
            return state

    def on_thinking_step(
        self,
        session_id: str,
        tool_posterior: Optional[Dict[str, float]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Candidate]:
        state = self.session(session_id)
        state.last_tool_posterior = dict(tool_posterior or {})
        self.logger.log(
            {
                "type": "thinking_step",
                "session_id": session_id,
                "tool_posterior": state.last_tool_posterior,
                "history": [event.signature() for event in state.history],
                "metadata": metadata or {},
                "timestamp": time.time(),
            }
        )
        candidates = self._build_candidates_from_posterior(state.last_tool_posterior)
        self._trigger_candidates(session_id, state, candidates, reason="thinking_step", metadata=metadata)
        return candidates

    def after_tool_call(
        self,
        session_id: str,
        tool_name: str,
        status: str,
        args: Optional[Dict[str, Any]] = None,
        result_meta: Optional[Dict[str, Any]] = None,
    ) -> List[Candidate]:
        state = self.session(session_id)
        event = ToolEvent(tool_name=tool_name, status=status, args=args or {})
        state.history.append(event)
        candidates = self.matcher.match(state.history)
        self._trigger_candidates(
            session_id,
            state,
            candidates,
            reason="after_tool_call",
            metadata={
                "tool_name": tool_name,
                "status": status,
                "result_meta": result_meta or {},
            },
        )
        return candidates

    def before_tool_call(
        self,
        session_id: str,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        state = self.session(session_id)
        image_alias = self.store.image_for_tool(tool_name)
        ready = False
        container_ready = False
        container_name = None
        container_status = None
        wait_performed = False
        pull_state: Optional[PullState] = None

        if image_alias is not None:
            pull_state = self.prewarmer.state_for(image_alias)
            container_status = pull_state.container_status
            if pull_state.container_status == "creating":
                wait_performed = True
                container_ready = self.prewarmer.wait_until_container_ready(
                    image_alias,
                    self.config.wait_for_pull_seconds,
                )
                pull_state = self.prewarmer.state_for(image_alias)
                container_status = pull_state.container_status
            elif pull_state.container_status == "ready" and pull_state.container_name:
                container_ready = True
            if not container_ready and pull_state.status == "pulling":
                wait_performed = True
                ready = self.prewarmer.wait_until_ready(
                    image_alias,
                    self.config.wait_for_pull_seconds,
                )
                pull_state = self.prewarmer.state_for(image_alias)
            elif pull_state.status == "ready":
                ready = True
            container_name = pull_state.container_name
            ready = ready or container_ready

        payload = {
            "session_id": session_id,
            "tool_name": tool_name,
            "tool_args": args or {},
            "image_alias": image_alias,
            "pull_status": None if pull_state is None else pull_state.status,
            "container_status": container_status,
            "container_ready": container_ready,
            "container_name": container_name,
            "wait_performed": wait_performed,
            "image_ready": ready,
            "last_triggered_image": state.last_triggered_image,
        }
        self.logger.log({"type": "before_tool_call", **payload})
        return payload

    def acquire_warm_container(
        self,
        tool_name: str,
        wait_seconds: float = 0.0,
    ) -> Dict[str, Any]:
        image_alias = self.store.image_for_tool(tool_name)
        if image_alias is None:
            return {
                "tool_name": tool_name,
                "image_alias": None,
                "container_ready": False,
                "container_name": None,
                "reason": "no_image_mapping",
            }
        if wait_seconds > 0:
            self.prewarmer.wait_until_container_ready(image_alias, wait_seconds)
        pull_state = self.prewarmer.state_for(image_alias)
        container_name = self.prewarmer.container_for(image_alias)
        return {
            "tool_name": tool_name,
            "image_alias": image_alias,
            "image": self.store.images[image_alias].image,
            "container_ready": container_name is not None,
            "container_name": container_name,
            "container_status": pull_state.container_status,
            "pull_status": pull_state.status,
            "container_error": pull_state.container_error,
        }

    def end_session(self, session_id: str) -> None:
        state = self.session(session_id)
        self.logger.log(
            {
                "type": "session_end",
                "session_id": session_id,
                "history": [event.signature() for event in state.history],
                "last_tool_posterior": state.last_tool_posterior,
                "last_triggered_image": state.last_triggered_image,
            }
        )
        with self._lock:
            self._sessions.pop(session_id, None)

    def shutdown(self) -> None:
        self.prewarmer.shutdown()

    def _build_candidates_from_posterior(self, posterior: Dict[str, float]) -> List[Candidate]:
        candidates: List[Candidate] = []
        for tool_name, probability in posterior.items():
            if probability < self.config.min_tool_probability:
                continue
            image_alias = self.store.image_for_tool(tool_name)
            if image_alias is None:
                continue
            candidates.append(
                Candidate(
                    source="posterior",
                    tool_name=tool_name,
                    image_alias=image_alias,
                    score=probability,
                )
            )
        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates

    def _trigger_candidates(
        self,
        session_id: str,
        state: SessionState,
        candidates: Sequence[Candidate],
        reason: str,
        metadata: Optional[Dict[str, Any]],
    ) -> None:
        filtered = [candidate for candidate in candidates if candidate.score >= self.config.min_pattern_score]
        if not filtered:
            filtered = list(candidates)
        selected = list(filtered[: self.config.max_candidates])
        state.last_candidates = selected
        for candidate in selected:
            if self.config.warmup_level == "container":
                self.prewarmer.request_container(candidate.image_alias)
            else:
                self.prewarmer.request_pull(candidate.image_alias)
            state.last_triggered_image = candidate.image_alias
            self.logger.log(
                {
                    "type": "speculation",
                    "session_id": session_id,
                    "reason": reason,
                    "tool_name": candidate.tool_name,
                    "image_alias": candidate.image_alias,
                    "score": candidate.score,
                    "source": candidate.source,
                    "warmup_level": self.config.warmup_level,
                    "rule_id": candidate.rule_id,
                    "metadata": metadata or {},
                }
            )


def load_runtime(
    config_path: Path,
    trace_path: Optional[Path] = None,
    runtime_overrides: Optional[RuntimeConfig] = None,
) -> PatternAwareRuntime:
    store = PatternStore.from_json(config_path)
    logger = JsonlTraceLogger(trace_path)
    return PatternAwareRuntime(store=store, config=runtime_overrides, logger=logger)
