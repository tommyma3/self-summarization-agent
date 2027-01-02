"""SWE-Smith sandbox adapter. Only the local runtime owns prompts and token history."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from functools import partial
import time
from typing import Any, Callable

from self_summarization_agent.models import Message
from self_summarization_agent.prompts import format_compacted_summary
from self_summarization_agent.rewards import trainable_turn_ids_from_records
from self_summarization_agent.runtime import EpisodeRuntime

RECAP_REVISION = "a7bd9c05d2c0f822427e11daf8347ad9f01980d4"
ENV_OPTIONS = dict(
    dataset="swe_smith", native_tool_calls=True, max_turns=200, observation_char_cap=6000,
    command_timeout_seconds=120, evaluation_timeout_seconds=600, e2b_timeout_seconds=5400,
)


def summary_regex(enable_thinking: bool) -> str:
    # A lazy wildcard still allows decoding through </summary> toward a
    # later close. Constrain SWE generation to the requested block, allowing
    # comparisons such as x < y and x<=2 without opening a tool call.
    thinking = r"[^<]*</think>\s*" if enable_thinking else ""
    return thinking + r"(?:<analysis>[^<]*</analysis>\s*)?<summary>(?:[^<]|<[= 0-9])+</summary>\s*"


@dataclass
class SweSmithBackend:
    system: str
    tools: list[dict]
    create_env: Callable
    validate: Callable
    max_concurrency: int = 8

    @classmethod
    def from_config(cls, config):
        try:
            from agent_system.envs.swe_agent.prompts import (
                TASK_INSTRUCTIONS, ToolCallError, parse_tool_action, tool_schemas,
            )
            from self_summarization_agent.swe_smith_env import SweSmithEnv
        except ImportError as exc:
            raise ImportError("Set up the pinned RECAP environment as described in docs/swe_smith.md") from exc

        env_type = SweSmithEnv
        if config.benchmark.sandbox_backend != "e2b":
            from self_summarization_agent.remote_docker import RemoteDockerEnv
            runtime = "runc" if config.benchmark.sandbox_backend == "remote_docker_runc" else "runsc"
            env_type = partial(RemoteDockerEnv, runtime=runtime)

        def validate(action):
            try:
                parse_tool_action(action, require_qwen_xml=False)
            except ToolCallError:
                return False
            return True

        def create_env():
            # The upstream semaphore counts *live* sandboxes. Every admitted slot must
            # be able to acquire one before the next batched generation.
            return env_type(
                data_path=config.dataset.swe_smith_path,
                e2b_create_concurrency=config.rollout.max_concurrent_episodes,
                **ENV_OPTIONS,
            )

        system = TASK_INSTRUCTIONS + (
            "\n\nA user message containing <summary> is your previous progress on the same issue. "
            "The repository still contains your edits. When asked for a continuation summary, "
            "preserve file paths, changes, test results, open questions and next steps."
        )
        return cls(system, tool_schemas(), create_env, validate, config.rollout.max_concurrent_episodes)


def _action(call):
    return {"tool_calls": [{"name": call.name, "arguments": call.arguments, "tool_call_id": call.id}]}


async def _batch(coroutines):
    # Cancel and drain siblings on error before closing their sandboxes.
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(coro) for coro in coroutines]
    return [task.result() for task in tasks]


class SweSmithRuntime(EpisodeRuntime):
    """One persistent sandbox per rollout, including repeated samples of the same task."""

    backend: SweSmithBackend
    _parallel_tool_calls = False

    def __post_init__(self):
        super().__post_init__()
        if self.native_parser is None:
            raise ValueError("SWE-Smith requires native token-in/token-out generation")

    @property
    def _action_tools(self):
        return self.backend.tools

    def _interval_messages(self, user_prompt, summary=None):
        messages = [Message(role="system", content=self.backend.system), Message(role="user", content=user_prompt)]
        if summary is not None:
            messages.append(Message(role="user", content=format_compacted_summary(summary)))
        return messages

    def _token_input(self, active, prompt):
        request = super()._token_input(active, prompt)
        if prompt.generation_kind == "summary":
            room = self._token_context_limit() - len(request.prompt_token_ids)
            return replace(request, max_new_tokens=min(room, self.max_summary_tokens),
                           response_regex=summary_regex(self.token_renderer.enable_thinking))
        return request

    def _valid_tool_round(self, calls):
        return len(calls) == 1 and self.backend.validate(_action(calls[0]))

    def _finish_answer(self, call, message):
        # finish() submits the filesystem. Keep any accompanying visible explanation.
        return message.content if not call.arguments else None

    def run_many_stream(self, episodes, *, max_active_episodes):
        max_active_episodes = min(max_active_episodes, self.backend.max_concurrency)
        self._envs: dict[int, Any] = {}
        with asyncio.Runner() as self._runner:
            try:
                yield from super().run_many_stream(episodes, max_active_episodes=max_active_episodes)
            finally:
                self._runner.run(self._close_all())

    async def _close_all(self):
        results = await asyncio.gather(*(env.close() for env in self._envs.values()), return_exceptions=True)
        self._envs.clear()
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _reset(self, active):
        env = self.backend.create_env()
        self._envs[id(active)] = env
        active.tool_call_counts = {"bash": 0, "str_replace_editor": 0}
        await env.reset(task_id=active.state.query_id)

    async def _run_episode(self, active, generate):
        # One coroutine owns the sandbox and ledger for the entire episode.
        # Its only outstanding operation is a reset, generation, tool or grade.
        await self._reset(active)
        while active.result is None:
            prompt = self._next_prompt(active)
            if prompt is None:
                break
            count = self._prompt_token_count(active, prompt)
            result = await generate(self._commit_token_input(active, prompt))
            action = self._route_generation(active, prompt, count, self._generated_output(result))
            if action is not None:
                await self._step(action)
                active.pending_summary = self._tool_round_boundary(active)
        await self._grade(active)
        return active.result

    def _run_completion_driven(self, episodes, max_active):
        stream = self._stream_episodes(episodes, max_active)
        try:
            while (batch := self._runner.run(anext(stream, None))) is not None:
                yield batch
        finally:
            self._runner.run(stream.aclose())

    async def _stream_episodes(self, episodes, max_active):
        inputs = iter(enumerate(episodes))
        pending = {}
        tasks = {}
        wake = asyncio.Event()
        serial = peak = 0
        generation_wait = sandbox_wait = 0.0

        def generate(request):
            nonlocal serial, peak
            request_id = str(serial)
            serial += 1
            self.model.submit_token_request(request_id, request)
            pending[request_id] = asyncio.get_running_loop().create_future()
            peak = max(peak, len(pending))
            wake.set()
            return pending[request_id]

        try:
            while True:
                while len(tasks) < max_active:
                    item = next(inputs, None)
                    if item is None:
                        break
                    index, episode = item
                    active = self._new_active_episode(*episode)
                    task = asyncio.create_task(self._run_episode(active, generate))
                    task.add_done_callback(lambda _: wake.set())
                    tasks[task] = index
                if not tasks:
                    return

                # Run sandbox I/O between engine steps. When all slots are
                # waiting on sandboxes, sleep until a submission or termination.
                await asyncio.sleep(0)
                finished = [(tasks.pop(task), task.result()) for task in list(tasks) if task.done()]
                if finished:
                    yield finished
                    continue
                started = time.monotonic()
                if not pending:
                    wake.clear()
                    await wake.wait()
                    sandbox_wait += time.monotonic() - started
                    continue
                poll = len(pending) < len(tasks)
                completions = self.model.completed_token_requests(poll=poll)
                generation_wait += time.monotonic() - started
                if not completions and not poll:
                    raise RuntimeError("No completions for outstanding SWE-Smith requests")
                for request_id, result in completions:
                    if request_id not in pending:
                        raise RuntimeError("Unexpected SWE-Smith generation request ID")
                    pending.pop(request_id).set_result(result)
        finally:
            self.collection_metrics.update(generation_requests=serial, peak_inflight_requests=peak,
                                           generation_wait_seconds=generation_wait,
                                           sandbox_only_wait_seconds=sandbox_wait)
            for task in tasks:
                task.cancel()
            try:
                self.model.abort_token_requests()
            finally:
                await asyncio.gather(*tasks, return_exceptions=True)

    def _advance_active_episodes(self, active_episodes):
        resets = [self._reset(active) for active in active_episodes if id(active) not in self._envs]
        if resets:
            self._runner.run(_batch(resets))
        super()._advance_active_episodes(active_episodes)
        finished = [active for active in active_episodes if active.result is not None]
        if finished:
            self._runner.run(_batch(self._grade(active) for active in finished))

    def _execute_pending_tool_actions(self, actions):
        self._runner.run(_batch(self._step(action) for action in actions))

    async def _step(self, action):
        active, call = action.active, action.calls[0]
        observations, reward, done, info = await self._envs[id(active)].step(_action(call))
        if (len(observations) != 1 or observations[0]["role"] != "tool"
                or observations[0]["tool_call_id"] != call.id):
            raise RuntimeError("Mismatched SWE-Smith observation")
        active.tool_call_counts[call.name] += 1
        self._apply_tool_results(action, [observations[0]["content"]])
        if done:
            # The environment grades the last permitted edit before returning.
            self._finalize_trajectory(active, active.state.messages, termination_kind="overlong",
                                      prompt=self._build_runtime_prompt(active.state))
            active.result = self._terminal_result(active, status="overlong", outcome="overlong")
            self._record_grade(active.result, reward, info)

    async def _grade(self, active):
        env = self._envs[id(active)]
        result = active.result
        if result.verification is None:
            if result.status == "completed":
                call = active.turn_records[-1]["tool_call_id"]
                response = await env.step({"tool_calls": [{"name": "finish", "arguments": {}, "tool_call_id": call}]})
            else:
                # Covers malformed actions/summaries and the compaction cap. No
                # evaluator output is ever appended to a model-visible interval.
                response = await env.truncate(reason=result.status)
            _, reward, done, info = response
            if not done:
                raise RuntimeError("SWE-Smith verifier did not terminate the episode")
            self._record_grade(result, reward, info)
        await env.close()
        del self._envs[id(active)]

    @staticmethod
    def _record_grade(result, reward, info):
        stats = info["evaluation_stats"]
        if type(stats["success"]) is not bool or reward != float(stats["success"]):
            raise ValueError("Inconsistent SWE-Smith test reward")
        result.verification = {
            "benchmark": "swe_smith", "instance_id": result.query_id,
            "resolved": stats["success"], "passed_tests": stats["passed_tests"],
            "total_tests": stats["total_tests"], "timed_out": stats["timed_out"],
            "patch": info["patch"],
        }
        if "failure_reason" in info:
            result.verification["failure_reason"] = info["failure_reason"]
        result.turn_rewards = {
            turn: float(reward) for turn in trainable_turn_ids_from_records(result.trajectory_records)
        }
