import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from self_summarization_agent.cache_step import _materialize_rollout_native_training_caches
from self_summarization_agent.config import load_train_config
from self_summarization_agent.dataset import load_query_examples
from self_summarization_agent.judge_step import judge_rollouts
from self_summarization_agent.launcher_utils import build_runtime
from self_summarization_agent.prompts import format_compacted_summary
from self_summarization_agent.rollout_collection import collect_rollouts
from self_summarization_agent.swe_smith import SweSmithBackend, summary_regex
from self_summarization_agent.trajectory import extract_training_samples
from test_tito import TokenModel, SUMMARY

CONFIG = "configs/train/swe_smith.yaml"
TASK = dict(instance_id="repo__bug", problem_statement="  Fix the regression\n", repo="org/repo",
            image_name="example", FAIL_TO_PASS=["secret_test"], PASS_TO_PASS=["private_test"])
BASH = "</think><tool_call><function=bash><parameter=command>pwd</parameter></function></tool_call><|im_end|>"
EDIT = ("</think><tool_call><function=str_replace_editor><parameter=command>str_replace</parameter>"
        "<parameter=path>a.py</parameter><parameter=old_str>    missing</parameter>"
        "<parameter=new_str>    fixed</parameter></function></tool_call><|im_end|>")
FINISH = "</think>Verified.<tool_call><function=finish></function></tool_call><|im_end|>"


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(TASK) + "\n")
    return load_train_config(CONFIG, {"dataset.swe_smith_path": str(path),
                                      "collection.train_task_count": 1, "training.group_size": 1})


def test_preset_and_dataset(config):
    assert config.rollout.gpu_ids == config.training.gpu_ids == config.rollout.cache_gpu_ids == [0, 1, 2, 3]
    assert config.rollout.completion_driven and config.rollout.tensor_parallel_size == 4
    assert config.rollout.balance_cache_misses and config.training.verl.fsdp.reuse_interval_boundaries
    with pytest.raises(ValueError, match="overlap_retrieval"):
        load_train_config(CONFIG, {"rollout.overlap_retrieval": True})
    assert config.runtime.context_threshold_tokens == 32768
    assert config.runtime.max_context_tokens == config.rollout.max_model_len == config.training.max_sequence_length == 65536
    fsdp = config.training.verl.fsdp
    assert fsdp.shard_recurrent_heads and not fsdp.param_offload and not fsdp.optimizer_offload
    for budget in (fsdp.ppo_max_token_len_per_gpu, fsdp.log_prob_max_token_len_per_gpu):
        assert budget * fsdp.ulysses_sequence_parallel_size == config.training.max_sequence_length
    assert config.runtime.max_summary_tokens == 8192 and config.runtime.max_compactions == 3
    assert not config.judge.enabled and not config.retrieval.persistent_worker
    example, = load_query_examples("", config.dataset, require_answers=True, seed=0)
    assert example.query == TASK["problem_statement"] and example.answer is None
    assert example.query_id == TASK["instance_id"]
    path = Path(config.dataset.swe_smith_path)
    path.write_text(json.dumps(dict(TASK, FAIL_TO_PASS=[])))
    with pytest.raises(ValueError, match="FAIL_TO_PASS"):
        load_query_examples("", config.dataset, require_answers=True, seed=0)
    path.write_text((json.dumps(TASK) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_query_examples("", config.dataset, require_answers=True, seed=0)
    with pytest.raises(ValueError, match="exact offline"):
        load_train_config(CONFIG, {"rollout.require_exact_token_ids": False})


class FakeEnv:
    def __init__(self):
        self.calls = []
        self.closed = False
        self.reason = None

    async def reset(self, task_id):
        self.task_id = task_id

    async def step(self, action):
        call, = action["tool_calls"]
        self.calls.append(call)
        if call["name"] == "finish":
            return await self.truncate("finish")
        return [dict(role="tool", content="observed", tool_call_id=call["tool_call_id"])], 0, False, {}

    async def truncate(self, reason):
        self.reason = reason
        solved = any(c["name"] == "str_replace_editor" for c in self.calls)
        return [], float(solved), True, dict(
            evaluation_stats=dict(success=solved, passed_tests=int(solved), total_tests=1, timed_out=False),
            patch="diff" if solved else "",
        )

    async def close(self):
        self.closed = True


@pytest.fixture
def backend(monkeypatch):
    envs = []

    def create():
        envs.append(FakeEnv())
        return envs[-1]

    def schema(name, *arguments):
        properties = {key: {"type": "string"} for key in arguments}
        return {"type": "function", "function": {"name": name, "parameters": {
            "type": "object", "properties": properties, "required": list(arguments)}}}

    tools = [schema("bash", "command"), schema("str_replace_editor", "command", "path", "old_str", "new_str"),
             schema("finish")]
    backend = SweSmithBackend("Repair the code.", tools, create, lambda action: True)
    monkeypatch.setattr(SweSmithBackend, "from_config", lambda config: backend)
    return backend, envs


def test_group_samples_have_independent_sandboxes_and_exact_ids(config, backend):
    adapter, envs = backend
    model = TokenModel([EDIT, BASH, FINISH, FINISH], native=True)
    runtime = build_runtime(model, adapter, config.runtime)
    solved, failed = runtime.run_many([("same", "issue")] * 2)
    assert len(envs) == 2 and all(env.closed for env in envs)
    assert envs[0].calls[0]["arguments"]["new_str"] == "    fixed"
    assert solved.turn_rewards == {"trajectory-1": 1.0}
    assert failed.turn_rewards == {"trajectory-1": 0.0}
    for result, env in zip((solved, failed), envs):
        assert result.status == "completed"
        record, = result.trajectory_records
        assert record["messages"][3]["tool_call_id"] == env.calls[0]["tool_call_id"]
        first, last = record["collection_tokens"]["generations"]
        assert last["prompt_token_ids"][:len(first["full_token_ids"])] == first["full_token_ids"]
        assert 999999 in last["full_token_ids"]


@pytest.mark.parametrize("thinking", [False, True])
def test_summary_decoding_ends_at_first_close_and_excludes_actions(thinking):
    prefix = "reasoning</think>\n" if thinking else ""
    pattern = re.compile(summary_regex(thinking))
    block = "<summary>Test x < 2 and y<=3.</summary>"
    call = BASH.removeprefix("</think>").removesuffix("<|im_end|>")
    for valid in (block, "<analysis>notes</analysis>\n" + block):
        assert pattern.fullmatch(prefix + valid)
    for invalid in (block + call + block, "Let me test this.\n" + call,
                    "<summary>" + call + "</summary>", block + block,
                    "Next: <function=bash>pwd</function>"):
        assert not pattern.fullmatch(prefix + invalid)


def test_plain_summary_still_compacts_when_supplied_by_backend(config, backend):
    adapter, _ = backend
    config.runtime.context_threshold_tokens = 1
    plain = "</think>Checked a.py. Run tests.<|im_end|>"
    model = TokenModel([EDIT, plain, FINISH], native=True)
    result = build_runtime(model, adapter, config.runtime).run("task", "issue")
    first, second = result.trajectory_records
    assert first["completion"].endswith(plain)
    assert second["messages"][2]["content"] == format_compacted_summary("Checked a.py. Run tests.")


@pytest.mark.parametrize("summary", [SUMMARY, "</think><summary>missing end<|im_end|>"])
def test_verified_patch_reward_survives_compaction_and_format_errors(tmp_path, config, backend, summary):
    adapter, envs = backend
    config.runtime.context_threshold_tokens = 1
    model = TokenModel([EDIT, summary, FINISH], native=True)
    raw = collect_rollouts(config, checkpoint_path=tmp_path, output_path=tmp_path / "raw.jsonl", generator=model)
    assert len(envs) == 1 and envs[0].closed
    assert model.requests[1].max_new_tokens == 8192
    assert model.requests[1].response_regex == summary_regex(model.enable_thinking)
    assert model.requests[0].response_regex is None
    assert "secret_test" not in raw.read_text() and "turn_rewards" not in json.loads(raw.read_text())
    judged = judge_rollouts(config, rollout_path=raw, output_path=tmp_path / "judged.jsonl")
    row = json.loads(judged.read_text())
    assert row["verification"]["patch"] == "diff"
    assert set(row["turn_rewards"].values()) == {1.0}
    row = _materialize_rollout_native_training_caches(row, checkpoint_id=row["policy_checkpoint_id"])
    records = row["trajectory_records"]
    samples = extract_training_samples(records, row["turn_rewards"], rollout_status=row["status"])
    assert all(sample.reward == 1 for sample in samples)
    assert records[0]["completion"].endswith(summary)
    if summary == SUMMARY:
        assert len(records) == len(samples) == 2 and envs[0].reason == "finish"
        assert records[1]["messages"][:2] == records[0]["messages"][:2]
        assert records[1]["messages"][2]["content"] == format_compacted_summary("evidence")
        assert records[1]["messages"][3]["role"] == "assistant"
        assert records[1]["tools"] == records[0]["tools"] == adapter.tools
    else:
        assert len(records) == len(samples) == 1 and envs[0].reason == "malformed_tool_call"
        assert sum(samples[0].completion_mask) == len(model.results[0].completion_token_ids)
    broken = json.loads(raw.read_text())
    del broken["verification"]
    raw.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="verification"):
        judge_rollouts(config, rollout_path=raw, output_path=judged)


def test_failed_generation_closes_all_sandboxes(config, backend):
    adapter, envs = backend
    model = TokenModel([], native=True)
    model.generate_token_batch = lambda requests: []
    with pytest.raises(ValueError, match="Batch generator"):
        build_runtime(model, adapter, config.runtime).run_many([("a", "issue"), ("b", "issue")])
    assert len(envs) == 2 and all(env.closed for env in envs)


class StreamingModel(TokenModel):
    completion_driven = True

    def __init__(self, outputs):
        super().__init__(outputs, native=True)
        self.pending = {}
        self.aborted = None

    def submit_token_request(self, request_id, request):
        self.pending[request_id], = self.generate_token_batch([request])

    def completed_token_requests(self, *, poll=False):
        # Return one at a time in reverse submission order.
        return [self.pending.popitem()]

    def abort_token_requests(self):
        self.aborted = len(self.pending)
        self.pending.clear()


@pytest.mark.parametrize("outputs", [
    [EDIT, FINISH],
    [EDIT, SUMMARY, BASH, SUMMARY, FINISH],
    [EDIT, "</think><summary>missing end<|im_end|>"],
    [EDIT, "</think><summary></summary><|im_end|>"],
    [EDIT, "</think><summary>" + "x" * 8193 + "</summary><|im_end|>"],
])
def test_streaming_preserves_batched_evidence(config, backend, outputs):
    adapter, envs = backend
    if outputs[1] != FINISH:
        config.runtime.context_threshold_tokens = 1
    batched = TokenModel(outputs, native=True)
    streamed = StreamingModel(outputs)
    expected = build_runtime(batched, adapter, config.runtime).run("task", "issue")
    actual = build_runtime(streamed, adapter, config.runtime).run("task", "issue")
    assert streamed.requests == batched.requests
    assert actual.trajectory_records == expected.trajectory_records
    assert actual.turn_rewards == expected.turn_rewards
    assert actual.verification == expected.verification
    assert actual.status == expected.status
    assert streamed.aborted == 0 and all(env.closed for env in envs)


@pytest.mark.parametrize("delay", ["reset", "step", "truncate"])
def test_streaming_refills_while_sandbox_busy(config, backend, monkeypatch, delay):
    adapter, envs = backend
    adapter.max_concurrency = 2
    release = asyncio.Event()
    original = getattr(FakeEnv, delay)

    async def delayed(self, *args, **kwargs):
        if len(envs) >= 2 and self is envs[1]:
            await asyncio.wait_for(release.wait(), timeout=5)
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(FakeEnv, delay, delayed)
    outputs = [FINISH, FINISH, EDIT, FINISH] if delay == "reset" else [FINISH, EDIT, FINISH, FINISH]
    model = StreamingModel(outputs)
    runtime = build_runtime(model, adapter, config.runtime)
    stream = runtime.run_many_stream([("same", "issue")] * 3, max_active_episodes=3)
    (first, result), = next(stream)
    assert first == 0 and not result.verification["resolved"]
    assert len(envs) == 2 and envs[0].closed and not envs[1].closed
    (third, result), = next(stream)
    assert third == 2 and len(envs) == 3 and envs[2].closed
    release.set()
    (second, result), = next(stream)
    assert second == 1 and result.verification["resolved"]
    assert list(stream) == [] and all(env.closed for env in envs)


def test_streaming_cancels_tools_and_aborts_requests_on_error(config, backend, monkeypatch):
    adapter, envs = backend
    cancelled = []

    async def step(self, action):
        if self.task_id == "error":
            raise ConnectionError("sandbox failure")
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(self.task_id)

    monkeypatch.setattr(FakeEnv, "step", step)
    model = StreamingModel([FINISH, BASH, BASH])
    runtime = build_runtime(model, adapter, config.runtime)
    with pytest.raises(ConnectionError, match="sandbox failure"):
        runtime.run_many([("pending", "a"), ("error", "b"), ("slow", "c")])
    assert cancelled == ["slow"] and model.aborted == 1
    assert all(env.closed for env in envs)


def test_streaming_early_close_releases_remaining_slots(config, backend):
    adapter, envs = backend
    model = StreamingModel([BASH, FINISH])
    runtime = build_runtime(model, adapter, config.runtime)
    stream = runtime.run_many_stream([("a", "one"), ("b", "two"), ("c", "three")], max_active_episodes=2)
    (index, _), = next(stream)
    assert index == 1
    stream.close()
    assert model.aborted == 1 and len(envs) == 2 and all(env.closed for env in envs)
    assert runtime.collection_metrics["peak_inflight_requests"] == 2


def test_streaming_rejects_duplicate_completion(config, backend):
    adapter, envs = backend
    model = StreamingModel([FINISH])
    model.completed_token_requests = lambda **kwargs: [model.pending.popitem()] * 2
    with pytest.raises(RuntimeError, match="request ID"):
        build_runtime(model, adapter, config.runtime).run("task", "issue")
    assert envs[0].closed and not envs[0].calls


def _stub_sandbox():
    return SimpleNamespace(
        episode_id="id", create_duration_seconds=0,
        edit=AsyncMock(return_value=dict(output="edited", error=False)),
        capture_patch=AsyncMock(return_value={"patch": "diff"}),
        evaluate=AsyncMock(return_value=dict(reward=1.0, resolved=True, passed_tests=2, total_tests=2,
                                              output="private_test", timed_out=False, duration_seconds=1)),
        close=AsyncMock(),
    )


def test_recap_environment_with_stubbed_e2b(config, monkeypatch):
    # Optional integration test exercises upstream task reset, editor and grading
    # without credentials, remote sandboxes or a model checkpoint.
    module = pytest.importorskip("agent_system.envs.swe_agent.e2b_episode")
    sandbox = _stub_sandbox()
    monkeypatch.setattr(module.E2BEpisode, "create", AsyncMock(return_value=sandbox))
    model = TokenModel([EDIT.removeprefix("</think>"), FINISH.removeprefix("</think>")], native=True)
    model.enable_thinking = False
    runtime = build_runtime(model, SweSmithBackend.from_config(config), config.runtime)
    result = runtime.run(TASK["instance_id"], TASK["problem_statement"])
    assert result.verification["resolved"]
    assert sandbox.evaluate.await_args.args[0]["FAIL_TO_PASS"] == TASK["FAIL_TO_PASS"]
    assert "private_test" not in str(result.trajectory_records)
    sandbox.close.assert_awaited_once()


@pytest.mark.parametrize("backend_name", ["e2b", "remote_docker_runc"])
def test_oversized_patch_only_fails_its_own_rollout(config, monkeypatch, backend_name):
    module = pytest.importorskip("agent_system.envs.swe_agent.e2b_episode")
    config.benchmark.sandbox_backend = backend_name
    config.runtime.context_threshold_tokens = 1
    good, large = _stub_sandbox(), _stub_sandbox()
    large.capture_patch.side_effect = module.SweAgentServiceError("patch_too_large", "too large", retryable=False)
    monkeypatch.setattr(module.E2BEpisode, "create", AsyncMock(side_effect=[good, large]))
    # StreamingModel finishes the second submission while the first is pending.
    model = StreamingModel([FINISH, EDIT, SUMMARY, FINISH])
    runtime = build_runtime(model, SweSmithBackend.from_config(config), config.runtime)
    solved, failed = runtime.run_many([(TASK["instance_id"], TASK["problem_statement"])] * 2)
    assert solved.turn_rewards == {"trajectory-1": 1.0}
    assert failed.turn_rewards == {"trajectory-1": 0.0, "trajectory-2": 0.0}
    assert failed.verification["resolved"] is False
    assert failed.verification["failure_reason"] == "patch_too_large"
    assert failed.verification["patch"] == ""
    first, last = failed.trajectory_records
    assert first["completion"].endswith(SUMMARY) and last["completion"].endswith(FINISH)
    assert model.aborted == 0
    large.evaluate.assert_not_awaited()
    for sandbox in (good, large):
        sandbox.close.assert_awaited_once()


@pytest.mark.parametrize("limit", ["max_turns", "malformed_summary"])
def test_oversized_patch_preserves_termination_and_last_event(config, monkeypatch, limit):
    module = pytest.importorskip("agent_system.envs.swe_agent.e2b_episode")
    from self_summarization_agent.swe_smith import ENV_OPTIONS

    sandbox = _stub_sandbox()
    sandbox.capture_patch.side_effect = module.SweAgentServiceError("patch_too_large", "too large", retryable=False)
    monkeypatch.setattr(module.E2BEpisode, "create", AsyncMock(return_value=sandbox))
    outputs = [EDIT]
    if limit == "max_turns":
        monkeypatch.setitem(ENV_OPTIONS, "max_turns", 1)
    else:
        config.runtime.context_threshold_tokens = 1
        outputs.append("</think><summary>missing end<|im_end|>")
    runtime = build_runtime(TokenModel(outputs, native=True), SweSmithBackend.from_config(config), config.runtime)
    result = runtime.run(TASK["instance_id"], TASK["problem_statement"])
    assert result.turn_rewards == {"trajectory-1": 0.0}
    assert result.verification["failure_reason"] == "patch_too_large"
    record, = result.trajectory_records
    if limit == "max_turns":
        assert result.status == "overlong"
        observation = record["messages"][-1]
        assert observation["role"] == "tool" and observation["content"] == "edited"
        assert observation["tool_call_id"] == result.turn_records[0]["tool_call_id"]
    else:
        assert result.status == "malformed_tool_call"
        assert record["completion"].endswith(outputs[-1])
    sandbox.close.assert_awaited_once()


def test_other_recap_errors_still_abort_collection(config, monkeypatch):
    module = pytest.importorskip("agent_system.envs.swe_agent.e2b_episode")
    sandbox = _stub_sandbox()
    sandbox.capture_patch.side_effect = module.SweAgentServiceError("git_error", "git failed", retryable=False)
    monkeypatch.setattr(module.E2BEpisode, "create", AsyncMock(return_value=sandbox))
    runtime = build_runtime(StreamingModel([FINISH]), SweSmithBackend.from_config(config), config.runtime)
    with pytest.raises(module.SweAgentServiceError, match="git failed"):
        runtime.run(TASK["instance_id"], TASK["problem_statement"])
    sandbox.close.assert_awaited_once()


def test_merged_resume_uses_saved_patch_reward_without_judge_or_resampling(config, backend, tmp_path):
    from self_summarization_agent.merged_collect_step import run_merged_collect

    raw = collect_rollouts(config, checkpoint_path=tmp_path, output_path=tmp_path / "raw.jsonl",
                           generator=TokenModel([EDIT, FINISH], native=True))
    outputs = run_merged_collect(
        config, config_path=CONFIG, checkpoint_path=tmp_path, train_raw_output=raw,
        train_judged_output=tmp_path / "judged.jsonl", train_cached_output=tmp_path / "cached.jsonl",
        resume=True,
    )
    row = json.loads(outputs["train_cached"].read_text())
    assert row["turn_rewards"] == {"trajectory-1": 1.0}
    record, = row["trajectory_records"]
    assert record["training_cache"]["input_ids"] == record["collection_tokens"]["full_token_ids"][:-1]
    assert len(backend[1]) == 1


def test_compaction_cap_grades_last_edit(config, backend):
    adapter, envs = backend
    config.runtime.context_threshold_tokens = 1
    config.runtime.max_compactions = 0
    model = TokenModel([EDIT], native=True)
    result = build_runtime(model, adapter, config.runtime).run("a", "issue")
    assert envs[0].reason == result.status == "overlong"
    assert result.turn_rewards == {"trajectory-1": 1.0}
    assert result.trajectory_records[0]["messages"][-1]["role"] == "tool"


@pytest.mark.parametrize("bad", [
    BASH.replace("command", "missing"),
    BASH.replace("<|im_end|>", "") + BASH.removeprefix("</think>"),
    FINISH.replace("</function>", "<parameter=answer>success</parameter></function>"),
])
def test_invalid_action_never_executes_and_still_grades(config, backend, bad):
    adapter, envs = backend
    model = TokenModel([bad], native=True)
    result = build_runtime(model, adapter, config.runtime).run("a", "issue")
    assert envs[0].calls == []
    assert envs[0].reason == result.status == "malformed_tool_call"
    assert result.turn_rewards == {"trajectory-1": 0.0}
    assert result.trajectory_records[0]["completion"].endswith(bad)
