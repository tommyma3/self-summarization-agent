"""SWE-Smith sandbox adapter. Only the local runtime owns prompts and token history."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from functools import partial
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
            from agent_system.envs.swe_agent.env import SweAgentEnv
            from agent_system.envs.swe_agent.prompts import (
                TASK_INSTRUCTIONS, ToolCallError, parse_tool_action, tool_schemas,
            )
        except ImportError as exc:
            raise ImportError("Set up the pinned RECAP environment as described in docs/swe_smith.md") from exc

        env_type = SweAgentEnv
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
        if self.native_parser is None or getattr(self.model, "completion_driven", False):
            raise ValueError("SWE-Smith requires batched native token-in/token-out generation")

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

    def _advance_active_episodes(self, active_episodes):
        resets = []
        for active in active_episodes:
            if id(active) not in self._envs:
                env = self.backend.create_env()
                self._envs[id(active)] = env
                active.tool_call_counts = {"bash": 0, "str_replace_editor": 0}
                resets.append(env.reset(task_id=active.state.query_id))
        if resets:
            self._runner.run(_batch(resets))
        super()._advance_active_episodes(active_episodes)
        finished = [active for active in active_episodes if active.result is not None]
        if finished:
            self._runner.run(_batch(self._grade(active) for active in finished))

    def _execute_pending_tool_actions(self, actions):
        if not actions:
            return
        replies = self._runner.run(_batch(
            self._envs[id(action.active)].step(_action(action.calls[0])) for action in actions
        ))
        for action, (observations, reward, done, info) in zip(actions, replies, strict=True):
            active, call = action.active, action.calls[0]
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
        result.turn_rewards = {
            turn: float(reward) for turn in trainable_turn_ids_from_records(result.trajectory_records)
        }
