import asyncio
import json
import os
from pathlib import Path
import runpy
import shutil
from types import SimpleNamespace

import pytest

from self_summarization_agent.config import load_train_config
from self_summarization_agent.swe_smith import SweSmithBackend

IMAGE = "jyangballin/swesmith.x86_64.tobymao_1776_sqlglot.036601ba"
TASK = dict(image_name=IMAGE, instance_id="task", problem_statement="fix", repo="test",
            FAIL_TO_PASS=["test.py::test_1"], PASS_TO_PASS=[])
CONFIG = "configs/train/swe_smith.yaml"


def test_manifest():
    manifest = runpy.run_path("scripts/swe_docker/prepare.py")["manifest"]
    special = "jyangballin/swesmith.x86_64.pydicom_1776_pydicom.7d361b3d"
    images = manifest([json.dumps(TASK), json.dumps(dict(image_name=special))])
    assert images[IMAGE] == IMAGE and images[special].endswith(":recap-v1")
    with pytest.raises(ValueError):
        manifest([json.dumps(dict(image_name="--privileged"))])


@pytest.fixture
def transport(tmp_path, monkeypatch):
    # Use real pipes and subprocesses. Only the SSH and Docker executables
    # are stand-ins. No task code or downloaded images are executed here.
    pytest.importorskip("agent_system.envs.swe_agent.env")
    from self_summarization_agent import remote_docker as module
    for name in ("worker.py", "command.py"):
        shutil.copy(Path("scripts/swe_docker") / name, tmp_path)
    (tmp_path / "images.json").write_text(json.dumps({IMAGE: IMAGE}))
    (tmp_path / "ssh").write_text("""#!/bin/sh
export SSH_ORIGINAL_COMMAND=swe-smith-v1
exec python3 -I "$TEST_ROOT/worker.py"
""")
    (tmp_path / "docker").write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
root = pathlib.Path(os.environ["TEST_ROOT"])
args = sys.argv[1:]
with (root / "log").open("a") as log:
    print(json.dumps(args), file=log)
if args[0] == "image":
    print("sha256:" + "b"*64)
elif args[0] == "exec":
    if args[-2] == "-c":
        os.execl(sys.executable, "python3", "-I", "-c", args[-1])
    else:
        (root / "uploaded").write_bytes(sys.stdin.buffer.read())
elif args[0] not in {"run", "rm"}:
    sys.exit(1)
''')
    for cmd in ("ssh", "docker"):
        (tmp_path / cmd).chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("TEST_ROOT", str(tmp_path))
    return module


@pytest.mark.parametrize("runtime", ["runsc", "runc"])
def test_transport_cancellation_and_cleanup(transport, tmp_path, runtime):
    async def exercise():
        sandbox = await transport.DockerSandbox.start(IMAGE, 60, runtime=runtime)
        opts = dict(user="swe-agent", cwd="/testbed")
        try:
            await sandbox.files.write("/tmp/swe-agent.patch", b'hello\x00world', user="root")
            assert (tmp_path / "uploaded").read_bytes() == b'hello\x00world'
            result = await sandbox.commands.run("printf 'ok'; echo err >&2; exit 3", timeout=5, **opts)
            assert (result.stdout, result.stderr, result.exit_code) == ("ok", "err\n", 3)
            handle = await sandbox.commands.run(
                "export PATH=/usr/bin; exec setsid /bin/bash -c 'sleep 60'", background=True, timeout=0, **opts)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(handle.wait(), 0.3)
            await handle.kill()
            result = await sandbox.commands.run("printf after", timeout=5, **opts)
            assert result.stdout == "after"
        finally:
            assert await sandbox.kill()
        assert not await sandbox.kill()

    asyncio.run(exercise())
    commands = [json.loads(line) for line in (tmp_path / "log").read_text().splitlines()]
    run, = [cmd for cmd in commands if cmd[0] == "run"]
    assert {f"--runtime={runtime}", "--network=none", "--security-opt=no-new-privileges"} <= set(run)
    assert commands[-1] == ["rm", "-f", run[run.index("--name") + 1]]
    assert all("docker.sock" not in arg for arg in run)


def test_image_change_rejected_before_launch(transport, tmp_path):
    with pytest.raises((ConnectionError, RuntimeError)):
        asyncio.run(transport.DockerSandbox.start(IMAGE, 60, "sha256:" + "a"*64))
    assert len((tmp_path / "log").read_text().splitlines()) == 1


def test_remote_recap_grades_in_fresh_container(tmp_path, monkeypatch):
    pytest.importorskip("agent_system.envs.swe_agent.env")
    from self_summarization_agent import remote_docker as module
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(TASK))
    config = load_train_config(CONFIG, {"dataset.swe_smith_path": str(tasks),
                                        "benchmark.sandbox_backend": "remote_docker"})
    env = SweSmithBackend.from_config(config).create_env()
    events = []

    class Sandbox:
        image_id = "sha256:" + "b" * 64

        def __init__(self, name):
            self.sandbox_id = name
            self.commands = self.files = self

        async def write(self, path, data, user):
            events.append((self.sandbox_id, path, data[:4]))

        async def run(self, command, **kwargs):
            async def wait():
                out = ""
                if "git " in command and " diff " in command:
                    out = "diff --git a/test b/test"
                elif "python -m pytest" in command:
                    out = "PASSED test.py::test_1"
                return SimpleNamespace(stdout=out, stderr="", exit_code=0)
            return SimpleNamespace(wait=wait)

        async def kill(self):
            events.append(("kill", self.sandbox_id))
            return True

    async def start(image, timeout, image_id, *, runtime):
        assert runtime == "runsc"
        assert image == IMAGE and timeout == 5400
        if image_id:
            assert image_id == Sandbox.image_id
            assert events[-1] == ("kill", "agent")
        return Sandbox("grader" if image_id else "agent")

    monkeypatch.setattr(module.DockerSandbox, "start", start)

    async def exercise():
        await env.reset(task_id="task")
        try:
            _, reward, done, info = await env.truncate(reason="limit")
            assert done and reward == 1 and info["patch"].startswith("diff")
        finally:
            await env.close()

    asyncio.run(exercise())
    assert events[-2:] == [("grader", "/tmp/swe-agent.patch", b"diff"), ("kill", "grader")]


def test_backend_is_opt_in_and_changes_collection_profile(tmp_path):
    pytest.importorskip("agent_system.envs.swe_agent.env")
    from self_summarization_agent.collection_contract import collection_profile_id
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(TASK))
    overrides = {"dataset.swe_smith_path": str(tasks)}
    default = load_train_config(CONFIG, overrides)
    assert default.benchmark.sandbox_backend == "e2b"
    overrides["benchmark.sandbox_backend"] = "remote_docker"
    remote = load_train_config(CONFIG, overrides)
    assert collection_profile_id(default, tmp_path) != collection_profile_id(remote, tmp_path)
    overrides["benchmark.sandbox_backend"] = "remote_docker_runc"
    standard = load_train_config(CONFIG, overrides)
    assert SweSmithBackend.from_config(standard).create_env().runtime == "runc"
    assert collection_profile_id(remote, tmp_path) != collection_profile_id(standard, tmp_path)
    overrides["benchmark.sandbox_backend"] = "unknown"
    with pytest.raises(ValueError, match="sandbox_backend"):
        load_train_config(CONFIG, overrides)
