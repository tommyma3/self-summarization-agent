"""RECAP sandbox transport over a pinned SSH connection, one process per sandbox."""
from __future__ import annotations

import asyncio
import base64
from contextlib import suppress
import json
import os
from pathlib import Path
from types import SimpleNamespace

from agent_system.envs.swe_agent.e2b_episode import E2BEpisode
from agent_system.envs.swe_agent.tasks import (
    load_swe_smith_task, resolve_swe_smith_data_file,
)

from self_summarization_agent.swe_smith_env import SweSmithEnv


class RemoteDockerEnv(SweSmithEnv):
    """Use RECAP's tool dispatch, hidden Git baseline, patch capture and grader."""

    def __init__(self, *, runtime, **options):
        super().__init__(**options)
        self.runtime = runtime

    async def reset(self, *, task_id):
        # The pinned SweAgentEnv.reset doesn't forward the episode's factory hook.
        # Our runtime owns the initial prompt and ignores reset's message view.
        await self.close()
        path = resolve_swe_smith_data_file(self.data_path, self.split)
        task = load_swe_smith_task(path, task_id)
        image = task["image_name"]
        image_id = None

        async def create(template, *, timeout, metadata, allow_internet_access, lifecycle):
            nonlocal image_id
            if allow_internet_access or lifecycle != {"on_timeout": "kill"}:
                raise ValueError("Unexpected sandbox policy")
            if template != task["template_name"] or metadata["task-id"] != task_id:
                raise ValueError("Unexpected sandbox request")
            sandbox = await DockerSandbox.start(image, timeout, image_id, runtime=self.runtime)
            # All grading attempts use the exact image the agent started from.
            image_id = sandbox.image_id
            return sandbox

        episode = await E2BEpisode.create(
            task_id=task_id, checkout_ref=task_id, template_name=task["template_name"],
            image_name=image, sandbox_factory=create, allow_git=False,
            timeout_seconds=self.e2b_timeout_seconds, create_concurrency=self.e2b_create_concurrency,
        )
        self.episode = episode
        self.episode_id = episode.episode_id
        self.task_id = task_id
        self.task = self.private_task = task


class _Command:
    """RECAP cancels wait() on timeout, then explicitly calls kill()."""

    def __init__(self, sandbox, request):
        self.sandbox = sandbox
        self.result = asyncio.create_task(sandbox.request(**request))

    async def wait(self):
        return SimpleNamespace(**await asyncio.shield(self.result))

    async def kill(self):
        if not self.result.done():
            self.sandbox.send({"op": "cancel"})
        try:
            await asyncio.wait_for(self.result, 10)
        except BaseException:
            # RECAP treats command cancellation as best effort. Never let an
            # ambiguous response be consumed by the next tool call.
            self.sandbox.process.stdin.close()
            raise


class DockerSandbox:
    def __init__(self, process):
        self.process = process
        self.files = self.commands = self
        self.closed = False

    @classmethod
    async def start(cls, image, timeout, image_id=None, *, runtime="runsc"):
        config = Path(os.environ.get("SWE_SSH_CONFIG", "~/.ssh/swe-smith/config")).expanduser()
        process = await asyncio.create_subprocess_exec(
            "ssh", "-T", "-F", str(config), "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
            "-oServerAliveInterval=15", "-oServerAliveCountMax=3", "swe-worker", "swe-smith-v1",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=32 << 20,
        )
        sandbox = cls(process)
        try:
            async with asyncio.timeout(960):
                result = await sandbox.request(op="start", image=image, timeout=timeout,
                                               image_id=image_id, runtime=runtime)
            if result["runtime"] != runtime:
                raise RuntimeError("Worker started unexpected Docker runtime")
            sandbox.sandbox_id = result["sandbox_id"]
            sandbox.image_id = result["image_id"]
            if image_id and sandbox.image_id != image_id:
                raise RuntimeError("SWE-Smith evaluator image changed")
            return sandbox
        except BaseException:
            # Preserve the original error if the worker already exited.
            with suppress(ConnectionError, TimeoutError):
                await sandbox.kill()
            raise

    def send(self, data):
        self.process.stdin.write(json.dumps(data).encode() + b"\n")

    async def request(self, **data):
        self.send(data)
        await self.process.stdin.drain()
        line = await self.process.stdout.readline()
        if not line:
            raise ConnectionError("SWE-Smith worker disconnected")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"SWE-Smith worker failed: {response['error']}")
        return response

    async def write(self, path, data, *, user):
        if user != "root":
            raise ValueError("Only RECAP can upload files")
        async with asyncio.timeout(60):
            await self.request(op="write", path=path, data=base64.b64encode(data).decode())

    async def run(self, command, *, cwd, user, timeout, background=False):
        handle = _Command(self, dict(op="run", command=command, cwd=cwd, user=user))
        if background:
            return handle
        try:
            return await asyncio.wait_for(handle.wait(), timeout)
        except (TimeoutError, asyncio.CancelledError):
            await handle.kill()
            raise

    async def kill(self):
        if self.closed:
            return False
        # EOF tells the worker to remove its container. A successful SSH exit
        # is the acknowledgement that RECAP can safely start the evaluator.
        self.process.stdin.close()
        try:
            async with asyncio.timeout(8):
                await self.process.stdout.read()
                code = await self.process.wait()
        except BaseException:
            if self.process.returncode is None:
                self.process.kill()
            await self.process.wait()
            raise
        if code:
            raise ConnectionError(f"SWE-Smith worker exited with status {code}")
        self.closed = True
        return True
